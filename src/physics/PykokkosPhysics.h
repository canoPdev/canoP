// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file PykokkosPhysics.h
 * \brief The physics of a model with kernels written in Python with pykokkos
 *        (simulation.physics = pykokkos, CMake option CANOP_ENABLE_PYKOKKOS).
 *
 * The kernels are those of python/canop/pykokkos/<model>.py: initial conditions, boundary
 * conditions, primitive variables and equation of state, stable time step, numerical fluxes of the
 * faces (hyperbolic and diffusion, with the faces of the domain), source terms, relaxations and
 * refinement criteria. pykokkos compiles them at the first call (directory CANOP_PYKOKKOS_CACHE)
 * and runs them on the arrays of canoP, without copy, with the Kokkos runtime of canoP.
 *
 * The Python code does not know the octree: after each change of the mesh this class gives it the
 * geometry of the blocks (cell centers, cell sizes, levels, faces at the border of the domain) and,
 * for each octant outside the domain, the octant inside the domain that it mirrors and the faces
 * it borders (as BoundaryFunctor).
 */
#ifndef CANOP_PHYSICS_PYKOKKOS_PHYSICS_H_
#define CANOP_PHYSICS_PYKOKKOS_PHYSICS_H_

#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/numpy.h>

#include <kalypsso/core/MeshMap.h> // key_to_value
#include <kalypsso/core/orchard_key_utils.h>

#include <init/BoundaryConditions.h> // cell_center
#include <physics/Physics.h>
#include <physics/PythonInterpreter.h>
#include <settings/Settings.h>

namespace canop
{

namespace py = pybind11;

template <size_t dim, typename Model, typename device_t>
class PykokkosPhysics : public Physics<dim, Model, device_t>
{
public:
  using Base = Physics<dim, Model, device_t>;
  using typename Base::Block;
  using typename Base::Ghosted;
  using typename Base::Mesh;
  using T = KernelTypes<dim, device_t>;
  using exec_space = typename T::exec_space;
  using key_t = kalypsso::orchard_key_t<dim>;

  static_assert(Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename device_t::memory_space>::accessible,
                "simulation.physics = pykokkos: the arrays are given to Python as numpy arrays (host memory)");

  PykokkosPhysics(Settings const & settings, Mesh const & geometry)
  {
    python::initialize(settings);
    call([&] {
      py::list xmin, length, periodic;
      for (int d = 0; d < 3; ++d)
      {
        xmin.append(geometry.domain.xmin[d]);
        length.append(geometry.domain.length[d]);
        periodic.append(d < int(dim) ? bool(geometry.periodic[d]) : true);
      }
      m_backend = py::module_::import("canop.pykokkos")
                    .attr("make_physics")(Model::NAME, int(dim), geometry.bx, xmin, length, periodic, geometry.scaling);
      m_refine_needs_primitive = m_backend.attr("refine_needs_primitive")().template cast<bool>();
    });
  }

  ~PykokkosPhysics() override
  {
    py::gil_scoped_acquire gil;
    m_backend = py::object();
  }

  void
  update_mesh(Mesh const & mesh) override
  {
    const int32_t num_owned = mesh.num_owned();
    const int32_t num_all = num_owned + mesh.num_ghosts;
    const int32_t num_total = mesh.info.local_num_quadrants_total();
    const int32_t first_out = mesh.info.first_outside_quad_local_id();
    const int32_t num_out = mesh.info.total_local_number_of_outside_quads();
    const int     bx = mesh.bx;
    auto          keys = mesh.keys;
    auto          hashmap = mesh.hashmap;
    const auto    domain = mesh.domain;
    const auto    scaling = mesh.scaling;
    const auto    brick = mesh.brick_sizes;
    const auto    periodic = mesh.periodic;

    // cell centers of the owned and MPI ghost octants
    kalypsso::block_size_t<dim> bs;
    for (size_t d = 0; d < dim; ++d)
      bs[d] = bx;
    m_centers = Block("centers", bs, int(dim), num_all);
    {
      auto        centers = m_centers;
      ICoord<dim> n, zero;
      for (size_t d = 0; d < dim; ++d)
      {
        n[d] = bx;
        zero[d] = 0;
      }
      for_each_cell<dim, exec_space>("canop::pykokkos::centers", 0, num_all, n, zero, KOKKOS_LAMBDA(int32_t iOct, ICoord<dim> const & c) {
        const auto x = cell_center<dim>(keys(iOct), c, bx, domain, scaling);
        for (size_t d = 0; d < dim; ++d)
          at<dim>(centers, c, int(d), iOct) = x[d];
      });
    }

    // cell size of every octant, level and faces at the border of the domain
    m_dx = Kokkos::View<real_t *, device_t>("dx", num_total);
    m_level = Kokkos::View<int32_t *, device_t>("level", num_all);
    m_border = Kokkos::View<int32_t *, device_t>("border", num_all);
    {
      auto dx = m_dx, level = m_level, border = m_border;
      Kokkos::parallel_for(
        "canop::pykokkos::geometry", Kokkos::RangePolicy<exec_space>(0, num_total), KOKKOS_LAMBDA(int32_t i) {
          dx(i) = cell_length<dim>(keys, i, bx, scaling);
          if (i < num_all)
          {
            level(i) = key_t::level(keys(i));
            int mask = 0;
            for (int face = 0; face < 2 * int(dim); ++face)
              if (key_t::is_at_domain_border(keys(i), face, brick))
                mask |= 1 << face;
            border(i) = mask;
          }
        });
    }

    // outside octants: the inside octant they mirror and the faces they border (BoundaryFunctor)
    m_bc_in = Kokkos::View<int32_t *, device_t>("bc_in", num_out);
    m_bc_faces = Kokkos::View<int32_t *, device_t>("bc_faces", num_out);
    {
      auto bc_in = m_bc_in, bc_faces = m_bc_faces;
      Kokkos::parallel_for(
        "canop::pykokkos::outside", Kokkos::RangePolicy<exec_space>(0, num_out), KOKKOS_LAMBDA(int32_t j) {
          const auto     key_out = keys(first_out + j);
          constexpr auto is_periodic = kalypsso::get_bool_array<dim>(true);
          auto           normal = key_t::get_outside_normal(key_out, brick, is_periodic);
          normal[IX] *= key_t::is_touching_face_X(key_out);
          normal[IY] *= key_t::is_touching_face_Y(key_out);
          if constexpr (dim == 3)
            normal[IZ] *= key_t::is_touching_face_Z(key_out);
          auto key_in = key_t::get_neighbor_key_same_level(key_out, normal, brick, periodic);
          key_t::reset_outside_bits(key_in);
          bc_in(j) = kalypsso::key_to_value(key_in, hashmap).second;
          int mask = 0;
          for (int face = 0; face < 2 * int(dim); ++face)
            if (key_t::is_at_domain_border(key_in, face, brick) and key_t::is_outside_dir(key_out, face / 2))
              mask |= 1 << face;
          bc_faces(j) = mask;
        });
    }
    Kokkos::fence();

    call([&] {
      m_backend.attr("update_mesh")(num_owned,
                                    num_all,
                                    first_out,
                                    num_out,
                                    np_block(m_centers),
                                    np_view(m_dx),
                                    np_view(m_level),
                                    np_view(m_border),
                                    np_view(m_bc_in),
                                    np_view(m_bc_faces));
    });
  }

  void
  initial_condition(Mesh const & mesh, Block U) override
  {
    call([&] { m_backend.attr("initial_condition")(np_block(U), mesh.num_owned()); });
  }

  void
  fill_boundaries(Mesh const &, Block U) override
  {
    call([&] { m_backend.attr("fill_boundaries")(np_block(U)); });
  }

  void
  cons_to_prim(Ghosted Ug, Ghosted Qg, int32_t num_octants) override
  {
    call([&] { m_backend.attr("cons_to_prim")(np_ghosted(Ug), np_ghosted(Qg), num_octants); });
  }

  void
  cons_to_prim_blocks(Block U, Block Q, int32_t num_octants) override
  {
    call([&] { m_backend.attr("cons_to_prim")(np_block(U), np_block(Q), num_octants); });
  }

  real_t
  max_inv_dt(Mesh const &, Block U) override
  {
    real_t res = -1;
    call([&] { res = m_backend.attr("max_inv_dt")(np_block(U)).template cast<real_t>(); });
    return res;
  }

  void
  fluxes(Mesh const & mesh, int dir, Ghosted Ug, Ghosted Qg, Ghosted const S[3], Block FluxesL, Block FluxesR, real_t dt)
    override
  {
    call([&] {
      m_backend.attr("fluxes")(dir,
                               np_ghosted(Ug),
                               np_ghosted(Qg),
                               np_ghosted(S[0]),
                               np_ghosted(S[1]),
                               np_ghosted(S[dim == 3 ? 2 : 1]),
                               np_block(FluxesL),
                               np_block(FluxesR),
                               mesh.num_owned() + mesh.num_ghosts,
                               dt);
    });
  }

  void
  sources(Block Uin, Block Uout, int32_t num_owned, real_t dt) override
  {
    call([&] { m_backend.attr("sources")(np_block(Uin), np_block(Uout), num_owned, dt); });
  }

  void
  relaxations(Block Uold, Block Unew, int32_t num_owned, real_t dt) override
  {
    call([&] { m_backend.attr("relaxations")(np_block(Uold), np_block(Unew), num_owned, dt); });
  }

  bool
  refine_needs_primitive() const override
  {
    return m_refine_needs_primitive;
  }

  void
  refine_flags(Mesh const & mesh, Ghosted Ug, Ghosted Qg, typename T::amrflags_view_t flags) override
  {
    static_assert(std::is_same_v<typename T::amrflags_view_t::value_type, int32_t>);
    call([&] {
      m_backend.attr("refine_flags")(
        np_ghosted(Ug), np_ghosted(Qg), np_view(flags), mesh.num_owned(), mesh.level_min, mesh.level_max);
    });
  }

private:
  //! the Python errors are canoP errors (reported by main)
  template <typename F>
  static void
  call(F && f)
  {
    try
    {
      f();
    }
    catch (py::error_already_set const & e)
    {
      throw std::runtime_error(std::string("simulation.physics = pykokkos: ") + e.what());
    }
  }

  //! numpy array on the memory of a canoP array (no copy, canoP keeps the ownership)
  template <typename V>
  static py::array_t<V>
  np_array(V * ptr, std::vector<py::ssize_t> shape)
  {
    return py::array_t<V>(shape, ptr, py::capsule(ptr, [](void *) {}));
  }

  template <typename V>
  static auto
  np_view(Kokkos::View<V *, device_t> const & v)
  {
    return np_array<V>(v.data(), { py::ssize_t(v.extent(0)) });
  }

  //! blocks as an array [octant][variable][cell] (index of the cell: i + nx (j + ny k))
  static py::array_t<real_t>
  np_block(Block const & a)
  {
    return np_array<real_t>(a.data(), { py::ssize_t(a.num_quadrants()), py::ssize_t(a.num_vars()), py::ssize_t(a.num_cells()) });
  }

  static py::array_t<real_t>
  np_ghosted(Ghosted a)
  {
    return np_block(a.data());
  }

  py::object m_backend;
  bool       m_refine_needs_primitive = false;

  // geometry of the mesh given to the Python code
  Block                              m_centers;
  Kokkos::View<real_t *, device_t>  m_dx;
  Kokkos::View<int32_t *, device_t> m_level, m_border, m_bc_in, m_bc_faces;
};

} // namespace canop

#endif // CANOP_PHYSICS_PYKOKKOS_PHYSICS_H_
