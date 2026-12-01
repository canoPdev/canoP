// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Simulation.h
 * \brief Finite volume solver on block-structured AMR, independent of the physical model.
 *
 * The model (`simulation.model`) is written in Python with pykokkos (`physics/<model>/`, see
 * Physics): its variables (number, names, non-conservative products) are known at run time and
 * its equations are in its kernels. The numerical options are read from the section `[simulation]`
 * of the input file (SchemeOptions), the options of the physics from the section `[physics]`.
 *
 * A time step applies the stages of the time integration, then the instantaneous relaxations.
 * A stage \f$ U \to U + \Delta t\,(L(U) + S(U)) \f$ (Simulation::euler_stage) computes:
 *  1. the ghost cells of the conservative state (two layers; the octants outside the domain hold
 *     the boundary conditions of the physics) and the primitive variables (physics);
 *  2. the limited slopes of the primitive variables (scheme/Slopes.h, `space_order = 2`); the
 *     diffusion fluxes compute their own unlimited gradients at the faces;
 *  3. for each direction, the left and right fluxes of the faces, boundary faces included
 *     (physics);
 *  4. the update of the cells with the fluxes of every direction (scheme/Update.h), conservative
 *     at coarse/fine faces;
 *  5. the rate sources \f$ S(U) \f$, such as gravity (physics).
 *
 * `time_order = 1` is one stage (forward Euler). `time_order = 2` is the strong stability
 * preserving Runge-Kutta scheme of order 2 (Heun):
 * \f[
 *   U_1 = U^n + \Delta t\,(L + S)(U^n), \qquad
 *   U_2 = U_1 + \Delta t\,(L + S)(U_1), \qquad
 *   U^{n+1} = \frac{1}{2}\,(U^n + U_2).
 * \f]
 * The instantaneous relaxations of the 7-equation model (projections onto the equilibrium) are
 * then applied to \f$ U^{n+1} \f$.
 *
 * `simulation.gru_enabled = 1` replaces the stages by the all-regime GRU scheme, first order, which
 * keeps the colour of a material interface strictly 0 or 1 (scheme/GRU.h,
 * Simulation::gru_time_step, for the models with a `physics/<model>/gru.py`).
 */
#ifndef CANOP_SIMULATION_H_
#define CANOP_SIMULATION_H_

#include <memory>
#include <string>
#include <vector>

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/SolverBase.h>
#include <kalypsso/core/HydroParams.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/AMRmesh.h>
#include <kalypsso/core/MeshMap.h>
#include <kalypsso/core/AMRContext.h>
#include <kalypsso/core/utils_block.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>
#ifdef KALYPSSO_CORE_USE_MPI
#  include <kalypsso/core/MeshGhostsExchanger.h>
#endif
#ifdef KALYPSSO_CORE_USE_HDF5
#  include <kalypsso/core/HDF5_Xdmf_Writer.h>
#endif

#include <python/Physics.h>
#include <scheme/GRU.h>
#include <scheme/SchemeOptions.h>
#include <settings/Settings.h>

namespace canop
{

/**
 * \brief Finite volume solver of a model of `physics/` on the AMR mesh of kalypsso-core.
 *
 * \tparam dim      dimension (2 or 3)
 * \tparam device_t Kokkos device of the data
 *
 * The state is stored in blocks of `bx * by (* bz)` cells, one block per octant of the p4est
 * forest. kalypsso::SolverBase runs the time loop and calls the overridden member functions.
 */
template <size_t dim, typename device_t>
class Simulation : public kalypsso::SolverBase
{
public:
  using DataArrayBlock_t = kalypsso::DataArrayBlock<dim, real_t, device_t>;
  using DataArrayBlockHost_t = kalypsso::DataArrayBlock<dim, real_t, kalypsso::HostDevice>;
  using DataArrayGhostedBlock_t = kalypsso::DataArrayGhostedBlock<dim, real_t, device_t>;
  using amr_hashmap_t = typename kalypsso::hashmap_base_t<device_t>::map_t;
  using ExecutionSpace = typename device_t::execution_space;
#ifdef KALYPSSO_CORE_USE_HDF5
  using HDF5_Xdmf_Writer_t = kalypsso::HDF5_Xdmf_Writer<dim, device_t>;
#endif

  //! Read the options, load the physics, allocate the arrays and set the initial state (initial
  //! condition or restart).
  Simulation(kalypsso::ParallelEnv const & par_env,
                     kalypsso::HydroParams const & params,
                     Settings const &              settings);
  ~Simulation() override = default;

  //! `<model>_<dim>d`, for example `onephase_2d`.
  std::string
  solver_name() const override
  {
    return m_model + "_" + std::to_string(dim) + "d";
  }

  //! Refine and coarsen the octants (refinement criterion of the physics), remap the state.
  void
  do_amr_cycle() override;
  //! Repartition the octants among the MPI ranks, with their state.
  void
  do_load_balancing() override;
  //! Stable time step of the local cells: `simulation.cfl` / max of 1/dt given by the physics.
  real_t
  compute_dt_local() override;
  //! One iteration: AMR cycle, load balancing, outputs and monitoring when due, then a time step.
  void
  next_iteration_impl() override;
  //! Write the state (HDF5/XDMF) and, unless pure_checkpoint, the fields of `io.write_variables`.
  void
  save_solution_impl(bool pure_checkpoint) override;
  //! Log the number of octants per level.
  void
  print_monitoring_info() override;
  //! Log the mesh, the timings and the number of cell updates per second.
  void
  print_monitoring_info_final() override;

  //! Write the p4est forest next to the last output (restart file).
  void
  save_mesh();

  //! Conservative state of the local octants.
  DataArrayBlock_t
  U()
  {
    return m_U;
  }

  //! Keys, hash map and mesh information of the local octants.
  std::shared_ptr<kalypsso::MeshMap<dim, device_t>>
  mesh_map()
  {
    return m_mesh_map;
  }

  //! Integral over the domain of each conservative variable (sum over the MPI ranks).
  std::vector<double>
  volume_integrals();

  //! Names of the conservative variables of the model.
  std::vector<std::string> const &
  cons_names() const
  {
    return m_physics->cons_names();
  }

  // Public because they launch KOKKOS_LAMBDA kernels: CUDA does not allow a device lambda in a
  // private or protected member function.

  //! Update the mesh data after a change of the forest (and the p4est ghost layer when
  //! reset_p4est_ghost is true).
  void
  update_mesh(bool reset_p4est_ghost);
  /**
   * \brief Fill m_Ug: the blocks of data with two ghost layers.
   *
   * \param data            state, synchronized (MPI ghost and outside octants filled)
   * \param with_mpi_ghosts also fill the blocks of the MPI ghost octants (exchanged with their
   *                        owners), otherwise the owned octants only
   */
  void
  fill_ghosted_cons(DataArrayBlock_t data, bool with_mpi_ghosts);
  //! Fill the blocks of m_Ug of the MPI ghost octants: those of the mirror octants of their owners.
  void
  exchange_ghosted();
  /**
   * \brief One time step of the GRU scheme (`simulation.gru_enabled`, scheme/GRU.h): interface
   *        states (physics), upwind transport with the draw at the material interface, end of the
   *        update (physics), relaxations.
   */
  void
  gru_time_step(real_t dt);
  //! The faces of the owned octants whose neighbor is coarser (m_gru_coarser), after a change of
  //! the mesh.
  void
  gru_update_coarser();
  //! GRU after the remap of an AMR cycle (m_U old state, m_U2 remapped state): copy on refinement,
  //! draw on coarsening across the interface, hydrostatic pressure of the moved states.
  void
  gru_remap(amr_hashmap_t hashmap_before);

private:
  //! Initial condition, refined level by level from `amr.level_min` to `amr.level_max`.
  void
  init_condition();
  //! Mesh and state of the restart files `run.restart_filename` (.p4est and .h5).
  void
  init_restart();
  //! Resize the state and the work arrays to the current mesh.
  void
  resize_solver_data();
  //! Resize the work arrays to the current mesh and give its geometry to the physics.
  void
  resize_auxiliary_data();
  //! Copy the state of the mirror octants into the MPI ghost octants of the other ranks.
  void
  synchronize_mpi_ghost_data(DataArrayBlock_t data);
  //! State of the octants outside the domain (boundary conditions of the physics).
  void
  fill_boundaries(DataArrayBlock_t data);
  //! Refinement flags of the owned octants (refinement criterion of the physics).
  void
  mark_cells();
  //! Adapt the forest to the flags and remap the state onto the new octants.
  void
  adapt_mesh_and_remap();
  /**
   * \brief One forward Euler stage on the owned cells:
   *        \f$ U_{out} = U_{in} + \Delta t\,(L(U_{in}) + S(U_{in})) \f$.
   *
   * Ghost cells and primitive variables of Uin, slopes, fluxes, update, rate sources.
   */
  void
  euler_stage(DataArrayBlock_t Uin, DataArrayBlock_t Uout, real_t dt);
  //! Advance m_U by dt: stages of the time integration, then relaxations.
  void
  time_step(real_t dt);
  //! The mesh as seen by the physics (geometry only when with_mesh is false).
  MeshContext<dim, device_t>
  mesh_context(bool with_mesh = true) const;

  Settings const &            m_settings;
  std::string                 m_model;             //!< `simulation.model`
  kalypsso::block_size_t<dim> m_block_sizes;       //!< cells per block in each direction
  kalypsso::brick_size_t<dim> m_brick_sizes;       //!< trees of the brick in each direction
  Kokkos::Array<bool, dim>    m_is_brick_periodic; //!< periodicity in each direction
  real_t                      m_scaling_factor;    //!< length of a tree (`amr.ltree`)
  DomainInfo                  m_domain;            //!< origin and lengths of the domain

  SchemeOptions m_opt;
  //! The kernels that know the equations of the model.
  std::unique_ptr<Physics<dim, device_t>> m_physics;

  std::shared_ptr<kalypsso::AMRmesh<dim>>            m_amr_mesh;
  std::shared_ptr<kalypsso::MeshMap<dim, device_t>> m_mesh_map;
#ifdef KALYPSSO_CORE_USE_MPI
  kalypsso::MeshGhostsExchanger<dim, real_t, device_t> m_mesh_ghosts_exchanger;
#endif
  kalypsso::AMRContext<dim, device_t> m_amr_context;

  //! Current state, and the state at the end of the time step (also used to remap and balance).
  DataArrayBlock_t        m_U, m_U2;
  DataArrayBlock_t        m_U1; //!< state after the first Runge-Kutta stage (time_order = 2)
  DataArrayBlockHost_t    m_Uhost;
  DataArrayGhostedBlock_t m_Ug;    //!< conservative variables with ghost cells (owned + ghosts)
  DataArrayGhostedBlock_t m_Ug_mg; //!< same for the MPI exchange (mirrors + ghosts)
  DataArrayGhostedBlock_t m_Qg;    //!< primitive variables with ghost cells
  //! Limited slopes of the primitive variables along x, y, z, with one ghost layer.
  DataArrayGhostedBlock_t m_Sx, m_Sy, m_Sz;
  //! Left and right fluxes of the faces of each direction (FluxesR only for the models with
  //! non-conservative products, m_physics->nonconservative()).
  DataArrayBlock_t        m_FluxesL[3], m_FluxesR[3];
  Kokkos::View<int32_t *, device_t> m_mirror_ids; //!< local index of the mirror octants

  // GRU (simulation.gru_enabled)
  //! Global samples of the transport and of the AMR.
  gru::Sampler m_gru_sampler;
  //! Interface states of the faces of each direction (gru::FaceVar).
  DataArrayBlock_t m_GruFaces[3];
  //! Work array of the owned cells (gru::WorkVar).
  DataArrayBlock_t m_GruWork;
  //! New minus old position of the states moved by an AMR cycle.
  DataArrayBlock_t m_GruOffsets;
  //! Faces of the owned octants whose neighbor is coarser (bit `2 dir + side`).
  Kokkos::View<int32_t *, device_t> m_gru_coarser;

#ifdef KALYPSSO_CORE_USE_HDF5
  std::shared_ptr<HDF5_Xdmf_Writer_t> m_hdf5_writer;
#endif
}; // class Simulation

} // namespace canop

#endif // CANOP_SIMULATION_H_
