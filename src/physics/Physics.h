// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Physics.h
 * \brief The physics of a model, as seen by the solver: the kernels that know the model.
 *
 * The solver (SolverFiniteVolume) owns the mesh, the ghost cells of the blocks (AMR, MPI), the
 * slopes of the primitive variables, the update of the cells with the fluxes (conservative at the
 * coarse/fine faces) and the time integration. Everything that knows the equations of the model
 * goes through this interface (simulation.physics):
 * - cpp (CppPhysics.h): the kernels of src/scheme and src/init, compiled with the model;
 * - pykokkos (PykokkosPhysics.h, CMake option CANOP_ENABLE_PYKOKKOS): kernels written in Python
 *   with pykokkos (python/canop/pykokkos), compiled at run time.
 *
 * Arrays: U, Uin, Uout are blocks without ghost cells (owned, MPI ghost and outside octants),
 * Ug, Qg the conservative and primitive states with 2 ghost cells per side (owned and MPI ghost
 * octants), S[d] the limited slopes along d with 1 ghost cell, FluxesL/FluxesR the left and right
 * fluxes of the faces of one direction, multiplied by dt/dx.
 */
#ifndef CANOP_PHYSICS_PHYSICS_H_
#define CANOP_PHYSICS_PHYSICS_H_

#include <kalypsso/core/AMRMeshInfo.h>

#include <init/ProblemsCommon.h>
#include <models/Variables.h>
#include <scheme/KernelUtils.h>

namespace canop
{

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

template <size_t dim, typename Model, typename device_t>
class Physics
{
public:
  using T = KernelTypes<dim, device_t>;
  using Block = typename T::DataArrayBlock_t;
  using Ghosted = typename T::DataArrayGhostedBlock_t;
  using Mesh = MeshContext<dim, device_t>;

  virtual ~Physics() = default;

  //! after each change of the mesh (before any other call on the new mesh)
  virtual void
  update_mesh(Mesh const &)
  {}

  //! initial state of the owned octants
  virtual void
  initial_condition(Mesh const & mesh, Block U) = 0;

  //! state of the cells of the octants outside the domain (boundary conditions)
  virtual void
  fill_boundaries(Mesh const & mesh, Block U) = 0;

  //! primitive variables of the octants 0 .. num_octants - 1 (Ug -> Qg, ghosted or not)
  virtual void
  cons_to_prim(Ghosted Ug, Ghosted Qg, int32_t num_octants) = 0;

  //! primitive variables of the owned octants, for the outputs (U -> Q, without ghost cells)
  virtual void
  cons_to_prim_blocks(Block U, Block Q, int32_t num_octants) = 0;

  //! max of the inverse of the stable time step over the owned and outside cells
  virtual real_t
  max_inv_dt(Mesh const & mesh, Block U) = 0;

  //! fluxes of the faces of direction dir of the owned and MPI ghost octants, times dt/dx
  virtual void
  fluxes(Mesh const & mesh, int dir, Ghosted Ug, Ghosted Qg, Ghosted const S[3], Block FluxesL, Block FluxesR, real_t dt) = 0;

  //! rate sources of a stage: Uout += dt S(Uin) on the owned cells
  virtual void
  sources(Block Uin, Block Uout, int32_t num_owned, real_t dt) = 0;

  //! instantaneous relaxations of Unew after the time step (Uold: state at the beginning)
  virtual void
  relaxations(Block Uold, Block Unew, int32_t num_owned, real_t dt) = 0;

  //! the refinement criterion needs the primitive variables Qg
  virtual bool
  refine_needs_primitive() const = 0;

  //! refinement flags of the owned octants
  virtual void
  refine_flags(Mesh const & mesh, Ghosted Ug, Ghosted Qg, typename T::amrflags_view_t flags) = 0;
};

} // namespace canop

#endif // CANOP_PHYSICS_PHYSICS_H_
