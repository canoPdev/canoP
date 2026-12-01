// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Physics.h
 * \brief The physics of a model as seen by the solver: its variables and its kernels, written in
 *        Python with pykokkos (`physics/<model>/`).
 *
 * The solver (Simulation) owns the mesh, the ghost cells of the blocks (AMR, MPI), the slopes of
 * the primitive variables, the update of the cells with the fluxes (conservative at coarse/fine
 * faces) and the time integration. Everything that depends on the equations of the model is in
 * `physics/<model>/`: its variables (number, names, non-conservative products), initial
 * conditions, boundary conditions, primitive variables and equation of state, stable time step,
 * numerical fluxes of the faces (hyperbolic and diffusion, boundary faces included), source terms,
 * relaxations and refinement criteria. pykokkos compiles the kernels at their first call (cache
 * directory `CANOP_PYKOKKOS_CACHE`) and runs them on the arrays of canoP, without copy, with the
 * Kokkos runtime of canoP.
 *
 * The Python code does not know the octree: after each change of the mesh, this class gives it
 * the geometry of the blocks (cell centers, cell sizes, levels, faces at the border of the domain)
 * and, for each octant outside the domain, the inside octant that it mirrors and the faces it
 * borders.
 *
 * Arrays:
 * - `U`, `Uin`, `Uout`: blocks without ghost cells (owned, MPI ghost and outside octants);
 * - `Ug`, `Qg`: conservative and primitive states with 2 ghost layers (owned and MPI ghost
 *   octants);
 * - `S[d]`: limited slopes along d, with 1 ghost layer;
 * - `FluxesL`, `FluxesR`: left and right fluxes of the faces of one direction, multiplied by
 *   dt/dx.
 *
 * They are given to Python as numpy arrays `[octant][variable][cell]` (cell index
 * `i + nx * (j + ny * k)`) on the memory of canoP. On a GPU this is device memory: Python never
 * reads it and only gives it to pykokkos as views of that memory space
 * (`canop_cpp.memory_space()`).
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

//! Geometry of the domain.
struct DomainInfo
{
  real_t xmin[3] = { 0, 0, 0 };   //!< lower corner
  real_t length[3] = { 1, 1, 1 }; //!< lengths along x, y, z
};

//! Coordinates of the center of cell c of an octant (blocks of bx cells per direction).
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

//! What the kernels of the physics may know of the mesh.
template <size_t dim, typename device_t>
struct MeshContext
{
  using T = KernelTypes<dim, device_t>;
  typename T::orchard_key_view_t keys;           //!< keys of the local octants
  typename T::amr_hashmap_t      hashmap;        //!< key -> local index of the octant
  kalypsso::AMRMeshInfo          info;           //!< numbers of local octants (owned, outside)
  int32_t                        num_ghosts = 0; //!< MPI ghost octants (after the owned ones)
  kalypsso::brick_size_t<dim>    brick_sizes;    //!< trees of the brick in each direction
  Kokkos::Array<bool, dim>       periodic;       //!< periodicity in each direction
  real_t                         scaling = 1;    //!< length of a tree
  DomainInfo                     domain;         //!< origin and lengths of the domain
  int                            bx = 4;         //!< cells per block in each direction
  //! Bounds of the octree levels (`amr.level_min`, `amr.level_max`).
  int                            level_min = 0, level_max = 0;

  //! Number of owned octants.
  int32_t
  num_owned() const
  {
    return info.local_num_quadrants();
  }
};

/**
 * \brief The physics of a model, written in Python with pykokkos (`physics/<model>/`).
 *
 * The member functions call the methods of the Python object returned by
 * `physics.make_physics()`, with the Kokkos arrays of canoP given as numpy arrays (no copy).
 * Python errors are rethrown as std::runtime_error.
 */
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

  /**
   * \brief Load the physics of a model.
   *
   * \param settings parameters of the run, read by the Python code through `canop_cpp`
   * \param model    `simulation.model`, a directory of `physics/`
   * \param geometry domain, periodicity, block size and tree length (its mesh is not used: the
   *                 mesh is given by update_mesh())
   */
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
      // the variables of the model
      py::dict variables = m_backend.attr("variables")();
      m_cons_names = variables["conservative"].template cast<std::vector<std::string>>();
      m_prim_names = variables["primitive"].template cast<std::vector<std::string>>();
      m_field_names = variables["fields"].template cast<std::vector<std::string>>();
      m_nonconservative = variables["nonconservative"].template cast<bool>();
      m_gru_colour = variables["gru_colour"].template cast<int>();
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

  //! Number of conservative variables.
  int
  ncons() const
  {
    return static_cast<int>(m_cons_names.size());
  }

  //! Number of primitive variables.
  int
  nprim() const
  {
    return static_cast<int>(m_prim_names.size());
  }

  //! The left and right fluxes of a face differ (non-conservative products): FluxesR is needed.
  bool
  nonconservative() const
  {
    return m_nonconservative;
  }

  //! Names of the conservative variables (outputs, checkpoints).
  std::vector<std::string> const &
  cons_names() const
  {
    return m_cons_names;
  }

  //! Names of the output fields (`io.write_variables`): the conservative variables first.
  std::vector<std::string> const &
  field_names() const
  {
    return m_field_names;
  }

  //! Give the geometry of a new mesh to the physics: after each change of the mesh, before any
  //! other call on it.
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

  //! Initial state of the owned octants.
  void
  initial_condition(Mesh const & mesh, Block U)
  {
    call([&] { m_backend.attr("initial_condition")(np_block(U), mesh.num_owned()); });
  }

  //! State of the cells of the octants outside the domain (boundary conditions).
  void
  fill_boundaries(Block U)
  {
    call([&] { m_backend.attr("fill_boundaries")(np_block(U)); });
  }

  //! Primitive variables of the octants 0 to num_octants - 1 (Ug -> Qg, with ghost cells).
  void
  cons_to_prim(Ghosted Ug, Ghosted Qg, int32_t num_octants)
  {
    call([&] { m_backend.attr("cons_to_prim")(np_ghosted(Ug), np_ghosted(Qg), num_octants); });
  }

  //! Primitive variables of the owned octants, for the outputs (U -> Q, without ghost cells).
  void
  cons_to_prim_blocks(Block U, Block Q, int32_t num_octants)
  {
    call([&] { m_backend.attr("cons_to_prim")(np_block(U), np_block(Q), num_octants); });
  }

  /**
   * \brief Output fields of the owned octants.
   *
   * \param U         conservative state (blocks without ghost cells)
   * \param Q         its primitive variables
   * \param out       out[k] receives the field fields[k]
   * \param num_owned number of owned octants
   * \param fields    indices of the fields in field_names()
   */
  void
  output_fields(Block U, Block Q, Block out, int32_t num_owned, std::vector<int> const & fields)
  {
    call([&] { m_backend.attr("output_fields")(np_block(U), np_block(Q), np_block(out), num_owned, fields); });
  }

  //! Maximum of the inverse of the stable time step over the owned and outside cells.
  real_t
  max_inv_dt(Block U)
  {
    real_t res = -1;
    call([&] { res = m_backend.attr("max_inv_dt")(np_block(U)).template cast<real_t>(); });
    return res;
  }

  /**
   * \brief Fluxes of the faces of direction dir of the owned and MPI ghost octants, times dt/dx.
   *
   * \param mesh    gives the number of owned and MPI ghost octants
   * \param dir     direction of the faces (0: x, 1: y, 2: z)
   * \param Ug      conservative state with its ghost cells
   * \param Qg      its primitive variables
   * \param S       limited slopes of Qg along x, y, z
   * \param FluxesL flux seen by the cell on the left of each face
   * \param FluxesR flux seen by the cell on the right (the same array as FluxesL for a
   *                conservative model)
   * \param dt      time step
   */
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

  //! Rate sources of a stage: Uout += dt S(Uin) on the owned cells.
  void
  sources(Block Uin, Block Uout, int32_t num_owned, real_t dt)
  {
    call([&] { m_backend.attr("sources")(np_block(Uin), np_block(Uout), num_owned, dt); });
  }

  //! Instantaneous relaxations of Unew after the time step (Uold: state at its beginning).
  void
  relaxations(Block Uold, Block Unew, int32_t num_owned, real_t dt)
  {
    call([&] { m_backend.attr("relaxations")(np_block(Uold), np_block(Unew), num_owned, dt); });
  }

  //! The refinement criterion needs the primitive variables Qg.
  bool
  refine_needs_primitive() const
  {
    return m_refine_needs_primitive;
  }

  //! Index of the colour variable of the GRU scheme (`COLOUR` of `physics/<model>/gru.py`), -1 when
  //! the model has no gru.py.
  int
  gru_colour() const
  {
    return m_gru_colour;
  }

  /**
   * \brief GRU with gravity: hydrostatic pressure in the ghost cells of the owned blocks copied
   *        from a coarser neighbor.
   *
   * \param Ug        conservative state with its ghost cells
   * \param coarser   faces of each owned octant whose neighbor is coarser (bit `2 dir + side`)
   * \param num_owned number of owned octants
   */
  void
  gru_ghosts(Ghosted Ug, Kokkos::View<int32_t *, device_t> coarser, int32_t num_owned)
  {
    call([&] { m_backend.attr("gru_ghosts")(np_ghosted(Ug), np_view(coarser), num_owned); });
  }

  //! GRU: interface states (scheme/GRU.h, gru::FaceVar) of the faces of direction dir of the owned
  //! and MPI ghost octants, from the primitive variables Qg.
  void
  gru_faces(Mesh const & mesh, int dir, Ghosted Qg, Block faces)
  {
    call([&] {
      m_backend.attr("gru_faces")(
        dir, np_ghosted(Qg), np_block(faces), mesh.num_owned() + mesh.num_ghosts);
    });
  }

  //! GRU: end of the update of the owned cells of Uout (Uin: state at the beginning of the time
  //! step, work: gru::WorkVar).
  void
  gru_finish(Block Uin, Block Uout, Block work, int32_t num_owned)
  {
    call([&] {
      m_backend.attr("gru_finish")(np_block(Uin), np_block(Uout), np_block(work), num_owned);
    });
  }

  //! GRU with gravity: hydrostatic pressure of the states moved by an AMR cycle (offsets: new minus
  //! old position of each cell, zero when it did not move).
  void
  gru_shift(Block U, Block offsets, int32_t num_owned)
  {
    call([&] { m_backend.attr("gru_shift")(np_block(U), np_block(offsets), num_owned); });
  }

  //! Refinement flags of the owned octants: 1 refine, -1 coarsen, 0 keep.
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
  //! Run f, rethrowing Python errors as std::runtime_error (reported by main).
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

  //! Numpy array on the memory of a canoP array (no copy, canoP keeps the ownership).
  template <typename V>
  static py::array_t<V>
  np_array(V * ptr, std::vector<py::ssize_t> shape)
  {
    return py::array_t<V>(shape, ptr, py::capsule(ptr, [](void *) {}));
  }

  //! One-dimensional view as a numpy array.
  template <typename V>
  static auto
  np_view(Kokkos::View<V *, device_t> const & v)
  {
    return np_array<V>(v.data(), { py::ssize_t(v.extent(0)) });
  }

  //! Blocks as an array `[octant][variable][cell]` (cell index `i + nx * (j + ny * k)`).
  static py::array_t<real_t>
  np_block(Block const & a)
  {
    return np_array<real_t>(a.data(), { py::ssize_t(a.num_quadrants()), py::ssize_t(a.num_vars()), py::ssize_t(a.num_cells()) });
  }

  //! Ghosted blocks as an array `[octant][variable][cell]`, ghost cells included.
  static py::array_t<real_t>
  np_ghosted(Ghosted a)
  {
    return np_block(a.data());
  }

  py::object               m_backend;
  bool                     m_refine_needs_primitive = false;
  bool                     m_nonconservative = false;
  int                      m_gru_colour = -1;
  std::vector<std::string> m_cons_names, m_prim_names, m_field_names;

  // geometry of the mesh given to the Python code
  Block                             m_centers;
  Kokkos::View<real_t *, device_t>  m_dx;
  Kokkos::View<int32_t *, device_t> m_level, m_border, m_bc_in, m_bc_faces;
};

} // namespace canop

#endif // CANOP_PYTHON_PHYSICS_H_
