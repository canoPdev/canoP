// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Simulation.h
 * \brief Finite volume solver on block AMR, independent of the physical model.
 *
 * Kokkos/kalypsso port of canoP-legacy Simulation<cons_t>. The model (simulation.model) is written
 * in Python with pykokkos (python/Physics.h, physics/<model>): its variables (numbers,
 * names, non-conservative products) are known at run time, its physics is in its kernels. The
 * numerical options are read from the [simulation] section of the input file (canoP-legacy names),
 * the files of the physics from the [physics] section.
 *
 * Time step: the stages of the time integration, then the instantaneous relaxations.
 *
 * A stage U -> U + dt (L(U) + S(U)) (euler_stage) is:
 *  1. ghost cells of the conservative state (ghost width 2, boundary conditions of the physics in
 *     the cells outside the domain), primitive variables (physics);
 *  2. limited slopes of the primitive variables (scheme/Slopes.h, space_order = 2; the diffusion
 *     fluxes compute their unlimited gradients at the faces from the primitive variables);
 *  3. for each direction, left and right fluxes of the faces (physics, with the faces of the
 *     domain);
 *  4. update of the cells with the fluxes of every direction (scheme/Update.h), conservative at
 *     the coarse/fine faces;
 *  5. rate sources S(U) (gravity, physics).
 *
 * time_order = 1: one stage (forward Euler). time_order = 2: Runge-Kutta of order 2 (SSP, Heun),
 *   U1 = U^n + dt (L + S)(U^n),  U2 = U1 + dt (L + S)(U1),  U^{n+1} = (U^n + U2) / 2.
 * The instantaneous relaxations of the 7 equations model (projections on the equilibrium) are
 * applied to U^{n+1}. canoP-legacy used the MUSCL-Hancock predictor for time_order = 2, which needed
 * the physical flux and the gravity of each model; the stages only need the fluxes of the faces
 * and the sources.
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
#include <scheme/SchemeOptions.h>
#include <settings/Settings.h>

namespace canop
{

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

  Simulation(kalypsso::ParallelEnv const & par_env,
                     kalypsso::HydroParams const & params,
                     Settings const &              settings);
  ~Simulation() override = default;

  std::string
  solver_name() const override
  {
    return m_model + "_" + std::to_string(dim) + "d";
  }

  void
  do_amr_cycle() override;
  void
  do_load_balancing() override;
  real_t
  compute_dt_local() override;
  void
  next_iteration_impl() override;
  void
  save_solution_impl(bool pure_checkpoint) override;
  void
  print_monitoring_info() override;
  void
  print_monitoring_info_final() override;

  //! write the p4est forest next to the last output (checkpoint)
  void
  save_mesh();

  DataArrayBlock_t
  U()
  {
    return m_U;
  }

  std::shared_ptr<kalypsso::MeshMap<dim, device_t>>
  mesh_map()
  {
    return m_mesh_map;
  }

  //! sum over the owned cells of each conservative variable times the cell volume
  std::vector<double>
  volume_integrals();

  //! names of the conservative variables of the model
  std::vector<std::string> const &
  cons_names() const
  {
    return m_physics->cons_names();
  }

  // public only because they launch kernels written as lambdas (KOKKOS_LAMBDA): Cuda does not
  // allow a device lambda in a private or protected member function
  void
  update_mesh(bool reset_p4est_ghost);
  //! ghost cells of the owned and MPI ghost octants (m_Ug), from U (synchronized)
  void
  fill_ghosted_cons(DataArrayBlock_t data, bool with_mpi_ghosts);

private:
  void
  init_condition();
  void
  init_restart();
  void
  resize_solver_data();
  void
  resize_auxiliary_data();
  void
  synchronize_mpi_ghost_data(DataArrayBlock_t data);
  void
  fill_boundaries(DataArrayBlock_t data);
  void
  mark_cells();
  void
  adapt_mesh_and_remap();
  //! Uout = Uin + dt (L(Uin) + S(Uin)) on the owned cells: ghost cells of Uin, fluxes, update, rate sources
  void
  euler_stage(DataArrayBlock_t Uin, DataArrayBlock_t Uout, real_t dt);
  void
  time_step(real_t dt);
  //! the mesh as seen by the physics (geometry only when with_mesh is false)
  MeshContext<dim, device_t>
  mesh_context(bool with_mesh = true) const;

  Settings const &            m_settings;
  std::string                 m_model; //!< simulation.model
  kalypsso::block_size_t<dim> m_block_sizes;
  kalypsso::brick_size_t<dim> m_brick_sizes;
  Kokkos::Array<bool, dim>    m_is_brick_periodic;
  real_t                      m_scaling_factor;
  DomainInfo                  m_domain;

  SchemeOptions m_opt;
  //! the kernels that know the equations of the model (physics)
  std::unique_ptr<Physics<dim, device_t>> m_physics;

  std::shared_ptr<kalypsso::AMRmesh<dim>>            m_amr_mesh;
  std::shared_ptr<kalypsso::MeshMap<dim, device_t>> m_mesh_map;
#ifdef KALYPSSO_CORE_USE_MPI
  kalypsso::MeshGhostsExchanger<dim, real_t, device_t> m_mesh_ghosts_exchanger;
#endif
  kalypsso::AMRContext<dim, device_t> m_amr_context;

  DataArrayBlock_t        m_U, m_U2;
  DataArrayBlock_t        m_U1; //!< state after the first stage of the Runge-Kutta scheme (time_order = 2)
  DataArrayBlockHost_t    m_Uhost;
  DataArrayGhostedBlock_t m_Ug;    //!< conservative variables with ghost cells (owned + ghosts)
  DataArrayGhostedBlock_t m_Ug_mg; //!< same for the MPI exchange (mirrors + ghosts)
  DataArrayGhostedBlock_t m_Qg;    //!< primitive variables with ghost cells
  DataArrayGhostedBlock_t m_Sx, m_Sy, m_Sz;
  //! left and right fluxes of the faces of each direction (FluxesR only for the models with
  //! non-conservative products, m_physics->nonconservative())
  DataArrayBlock_t        m_FluxesL[3], m_FluxesR[3];
  Kokkos::View<int32_t *, device_t> m_mirror_ids; //!< local index of the mirror octants

#ifdef KALYPSSO_CORE_USE_HDF5
  std::shared_ptr<HDF5_Xdmf_Writer_t> m_hdf5_writer;
#endif
}; // class Simulation

} // namespace canop

#endif // CANOP_SIMULATION_H_
