// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Physics.h
 * \brief The physics of a model, as seen by the solver: its variables and its kernels, written in
 *        Python with pykokkos (physics/<model>).
 *
 * The solver (Simulation) owns the mesh, the ghost cells of the blocks (AMR, MPI), the
 * slopes of the primitive variables, the update of the cells with the fluxes (conservative at the
 * coarse/fine faces) and the time integration. Everything that knows the equations of the model
 * is in physics/<model>: its variables (numbers, names, non-conservative products), initial
 * conditions, boundary conditions, primitive
 * variables and equation of state, stable time step, numerical fluxes of the faces (hyperbolic and
 * diffusion, with the faces of the domain), source terms, relaxations and refinement criteria.
 * pykokkos compiles the kernels at their first call (directory CANOP_PYKOKKOS_CACHE) and runs
 * them on the arrays of canoP, without copy, with the Kokkos runtime of canoP.
 *
 * The Python code does not know the octree: after each change of the mesh this class gives it the
 * geometry of the blocks (cell centers, cell sizes, levels, faces at the border of the domain) and,
 * for each octant outside the domain, the octant inside the domain that it mirrors and the faces
 * it borders.
 *
 * Arrays: U, Uin, Uout are blocks without ghost cells (owned, MPI ghost and outside octants),
 * Ug, Qg the conservative and primitive states with 2 ghost cells per side (owned and MPI ghost
 * octants), S[d] the limited slopes along d with 1 ghost cell, FluxesL/FluxesR the left and right
 * fluxes of the faces of one direction, multiplied by dt/dx. They are given to Python as numpy
 * arrays [octant][variable][cell] (index of the cell: i + nx (j + ny k)) on the memory of canoP:
 * device memory on a GPU, never read in Python, only given to pykokkos as views of that memory
 * space (canop_cpp.memory_space()).
 */
#ifndef CANOP_PYTHON_PHYSICS_H_
#define CANOP_PYTHON_PHYSICS_H_

#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <kalypsso/core/AMRMeshInfo.h>
#include <kalypsso/core/MeshMap.h> // key_to_value
#include <kalypsso/core/orchard_key_utils.h>

#include <python/PythonInterpreter.h>
#include <scheme/KernelUtils.h>
#include <settings/Settings.h>

namespace canop
{

namespace py = pybind11;

//! geometry of the domain
struct DomainInfo
{
  real_t xmin[3] = { 0, 0, 0 };
  real_t length[3] = { 1, 1, 1 };
};

//! real space coordinates of the center of cell c of octant key
template <size_t dim>
KOKKOS_INLINE_FUNCTION Kokkos::Array<real_t, dim>
cell_center(uint64_t key, ICoord<dim> const & c, int bx, DomainInfo const & dom, real_t scaling)
{
  const auto                 v = kalypsso::orchard_key_to_cell_coord<dim>(key, c, bx);
  Kokkos::Array<real_t, dim> x;
  for (size_t d = 0; d < dim; ++d)
    x[d] = dom.xmin[d] + scaling * v[d];
  return x;
}

//! what the physics kernels may know of the mesh
template <size_t dim, typename device_t>
struct MeshContext
{
  using T = KernelTypes<dim, device_t>;
  typename T::orchard_key_view_t keys;
  typename T::amr_hashmap_t      hashmap;
  kalypsso::AMRMeshInfo          info;
  int32_t                        num_ghosts = 0; //!< MPI ghost octants (after the owned ones)
  kalypsso::brick_size_t<dim>    brick_sizes;
  Kokkos::Array<bool, dim>       periodic;
  real_t                         scaling = 1;
  DomainInfo                     domain;
  int                            bx = 4;
  int                            level_min = 0, level_max = 0;

  int32_t
  num_owned() const
  {
    return info.local_num_quadrants();
  }
};

template <size_t dim, typename device_t>
class Physics
{
public:
  using T = KernelTypes<dim, device_t>;
  using Block = typename T::DataArrayBlock_t;
  using Ghosted = typename T::DataArrayGhostedBlock_t;
  using Mesh = MeshContext<dim, device_t>;
  using exec_space = typename T::exec_space;
  using key_t = kalypsso::orchard_key_t<dim>;

  static_assert(std::is_same_v<typename device_t::memory_space, Kokkos::DefaultExecutionSpace::memory_space>,
                "the physics (pykokkos) takes the arrays in the memory of the default execution space "
                "(canop_cpp.memory_space)");

  //! the physics of the model (simulation.model) on the domain of geometry (without mesh)
  Physics(Settings const & settings, std::string const & model, Mesh const & geometry)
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
      m_backend = py::module_::import("physics")
                    .attr("make_physics")(model, int(dim), geometry.bx, xmin, length, periodic, geometry.scaling);
      m_refine_needs_primitive = m_backend.attr("refine_needs_primitive")().template cast<bool>();
      m_needs_gradients = m_backend.attr("needs_gradients")().template cast<bool>();
      // the variables of the model
      py::dict variables = m_backend.attr("variables")();
      m_cons_names = variables["conservative"].template cast<std::vector<std::string>>();
      m_prim_names = variables["primitive"].template cast<std::vector<std::string>>();
      m_field_names = variables["fields"].template cast<std::vector<std::string>>();
      m_nonconservative = variables["nonconservative"].template cast<bool>();
    });
  }

  ~Physics()
  {
    py::gil_scoped_acquire gil;
    m_backend = py::object();
  }

  Physics(Physics const &) = delete;
  Physics &
  operator=(Physics const &) = delete;

  //! number of conservative variables
  int
  ncons() const
  {
    return static_cast<int>(m_cons_names.size());
  }

  //! number of primitive variables
  int
  nprim() const
  {
    return static_cast<int>(m_prim_names.size());
  }

  //! the left and right fluxes of a face differ (non-conservative products): FluxesR is needed
  bool
  nonconservative() const
  {
    return m_nonconservative;
  }

  //! names of the conservative variables (outputs, checkpoints)
  std::vector<std::string> const &
  cons_names() const
  {
    return m_cons_names;
  }

  //! names of the output fields (io.write_variables): the conservative variables, then the others
  std::vector<std::string> const &
  field_names() const
  {
    return m_field_names;
  }

  //! after each change of the mesh (before any other call on the new mesh)
  void
  update_mesh(Mesh const & mesh)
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
      for_each_cell<dim, exec_space>("canop::physics::centers", 0, num_all, n, zero, KOKKOS_LAMBDA(int32_t iOct, ICoord<dim> const & c) {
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
      auto dx = m_dx;
      auto level = m_level;
      auto border = m_border;
      Kokkos::parallel_for(
        "canop::physics::geometry", Kokkos::RangePolicy<exec_space>(0, num_total), KOKKOS_LAMBDA(int32_t i) {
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

    // outside octants: the inside octant they mirror and the faces they border
    m_bc_in = Kokkos::View<int32_t *, device_t>("bc_in", num_out);
    m_bc_faces = Kokkos::View<int32_t *, device_t>("bc_faces", num_out);
    {
      auto bc_in = m_bc_in, bc_faces = m_bc_faces;
      Kokkos::parallel_for(
        "canop::physics::outside", Kokkos::RangePolicy<exec_space>(0, num_out), KOKKOS_LAMBDA(int32_t j) {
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

  //! initial state of the owned octants
  void
  initial_condition(Mesh const & mesh, Block U)
  {
    call([&] { m_backend.attr("initial_condition")(np_block(U), mesh.num_owned()); });
  }

  //! state of the cells of the octants outside the domain (boundary conditions)
  void
  fill_boundaries(Block U)
  {
    call([&] { m_backend.attr("fill_boundaries")(np_block(U)); });
  }

  //! primitive variables of the octants 0 .. num_octants - 1 (Ug -> Qg, with ghost cells)
  void
  cons_to_prim(Ghosted Ug, Ghosted Qg, int32_t num_octants)
  {
    call([&] { m_backend.attr("cons_to_prim")(np_ghosted(Ug), np_ghosted(Qg), num_octants); });
  }

  //! primitive variables of the owned octants, for the outputs (U -> Q, without ghost cells)
  void
  cons_to_prim_blocks(Block U, Block Q, int32_t num_octants)
  {
    call([&] { m_backend.attr("cons_to_prim")(np_block(U), np_block(Q), num_octants); });
  }

  //! output fields fields (indices in field_names) of the owned octants: out[k] the field fields[k],
  //! from U and its primitive variables Q (blocks without ghost cells)
  void
  output_fields(Block U, Block Q, Block out, int32_t num_owned, std::vector<int> const & fields)
  {
    call([&] { m_backend.attr("output_fields")(np_block(U), np_block(Q), np_block(out), num_owned, fields); });
  }

  //! max of the inverse of the stable time step over the owned and outside cells
  real_t
  max_inv_dt(Block U)
  {
    real_t res = -1;
    call([&] { res = m_backend.attr("max_inv_dt")(np_block(U)).template cast<real_t>(); });
    return res;
  }

  //! fluxes of the faces of direction dir of the owned and MPI ghost octants, times dt/dx
  void
  fluxes(Mesh const & mesh, int dir, Ghosted Ug, Ghosted Qg, Ghosted const S[3], Block FluxesL, Block FluxesR, real_t dt)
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

  //! rate sources of a stage: Uout += dt S(Uin) on the owned cells
  void
  sources(Block Uin, Block Uout, int32_t num_owned, real_t dt)
  {
    call([&] { m_backend.attr("sources")(np_block(Uin), np_block(Uout), num_owned, dt); });
  }

  //! instantaneous relaxations of Unew after the time step (Uold: state at the beginning)
  void
  relaxations(Block Uold, Block Unew, int32_t num_owned, real_t dt)
  {
    call([&] { m_backend.attr("relaxations")(np_block(Uold), np_block(Unew), num_owned, dt); });
  }

  //! the refinement criterion needs the primitive variables Qg
  bool
  refine_needs_primitive() const
  {
    return m_refine_needs_primitive;
  }

  //! the diffusion fluxes need the gradients of the primitive variables (slopes)
  bool
  needs_gradients() const
  {
    return m_needs_gradients;
  }

  //! refinement flags of the owned octants
  void
  refine_flags(Mesh const & mesh, Ghosted Ug, Ghosted Qg, typename T::amrflags_view_t flags)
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
      throw std::runtime_error(std::string("physics (physics): ") + e.what());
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

  py::object               m_backend;
  bool                     m_refine_needs_primitive = false;
  bool                     m_needs_gradients = false;
  bool                     m_nonconservative = false;
  std::vector<std::string> m_cons_names, m_prim_names, m_field_names;

  // geometry of the mesh given to the Python code
  Block                             m_centers;
  Kokkos::View<real_t *, device_t>  m_dx;
  Kokkos::View<int32_t *, device_t> m_level, m_border, m_bc_in, m_bc_faces;
};

} // namespace canop

#endif // CANOP_PYTHON_PHYSICS_H_
