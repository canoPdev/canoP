// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Simulation_impl.h
 * \brief Member functions of Simulation, compiled with each executable (canoP.cpp).
 */
#ifndef CANOP_SIMULATION_IMPL_H_
#define CANOP_SIMULATION_IMPL_H_

#include <Simulation.h>

#include <kalypsso/core/config_utils.h>
#include <kalypsso/core/brick_utils.h>
#include <kalypsso/core/FillBlockGhostCells.h>
#include <kalypsso/core/UserDataRemapper.h>
#include <kalypsso/core/AMRMeshMonitoring.h>
#include <kalypsso/core/io_utils.h>
#include <kalypsso/utils/log/kalypsso_log.h>
#ifdef KALYPSSO_CORE_USE_MPI
#  include <kalypsso/core/MeshPartitioner.h>
#endif
#ifdef KALYPSSO_CORE_USE_HDF5
#  include <kalypsso/core/HDF5_Xdmf_Reader.h>
#endif

#include <scheme/GRU.h>
#include <scheme/Slopes.h>
#include <scheme/Update.h>
#include <scheme/RungeKutta.h>

namespace canop
{

using kalypsso::spdlog_mpi_rank; // used by the KALYPSSO_INFO macro
using kalypsso::HydroParams;
using kalypsso::ParallelEnv;

//! Block sizes with g ghost layers on each side.
template <size_t dim, typename device_t>
static kalypsso::block_size_t<dim>
ghosted_size(kalypsso::block_size_t<dim> b, int g)
{
  for (size_t d = 0; d < dim; ++d)
    b[d] += 2 * g;
  return b;
}

// =============================================================================
template <size_t dim, typename device_t>
Simulation<dim, device_t>::Simulation(ParallelEnv const & par_env,
                                                             HydroParams const & params,
                                                             Settings const &    settings)
  : SolverBase(par_env, params, settings.config_map())
  , m_settings(settings)
  , m_model(settings.getString("simulation", "model", "onephase"))
  , m_block_sizes(kalypsso::get_block_sizes<dim>(settings.config_map()))
  , m_brick_sizes(kalypsso::get_brick_sizes<dim>(settings.config_map()))
  , m_is_brick_periodic(kalypsso::get_brick_periodicity<dim>(settings.config_map()))
  , m_scaling_factor(kalypsso::get_scaling_factor(settings.config_map()))
  , m_opt(SchemeOptions::read(settings))
  , m_amr_mesh(std::make_shared<kalypsso::AMRmesh<dim>>(par_env, settings.config_map()))
  , m_mesh_map(std::make_shared<kalypsso::MeshMap<dim, device_t>>(settings.config_map(), par_env))
#ifdef KALYPSSO_CORE_USE_MPI
  , m_mesh_ghosts_exchanger(settings.config_map(), par_env, *m_amr_mesh, *m_mesh_map)
#endif
  , m_amr_context(0)
#ifdef KALYPSSO_CORE_USE_HDF5
  , m_hdf5_writer(std::make_shared<HDF5_Xdmf_Writer_t>(m_par_env, m_config_map, m_mesh_map))
#endif
{
  constexpr int ghost_width = 2;
  for (size_t d = 0; d < dim; ++d)
  {
    if (m_block_sizes[d] < 2 * ghost_width)
      throw std::runtime_error("block sizes (amr.bx, by, bz) must be >= 4");
    m_domain.length[d] = m_scaling_factor * m_brick_sizes[d];
  }
  m_domain.xmin[IX] = settings.getReal("mesh", "xmin", 0.0);
  m_domain.xmin[IY] = settings.getReal("mesh", "ymin", 0.0);
  m_domain.xmin[IZ] = settings.getReal("mesh", "zmin", 0.0);

  m_physics = std::make_unique<Physics<dim, device_t>>(settings, m_model, mesh_context(false));
  const int ncons = m_physics->ncons();
  const int nprim = m_physics->nprim();

  const auto gs2 = ghosted_size<dim, device_t>(m_block_sizes, 2);
  const auto gs1 = ghosted_size<dim, device_t>(m_block_sizes, 1);
  m_U = DataArrayBlock_t("U", m_block_sizes, ncons, 0);
  m_U2 = DataArrayBlock_t("U2", m_block_sizes, ncons, 0);
  m_Uhost = DataArrayBlock_t::create_host_mirror_view(m_U);
  m_Ug = DataArrayGhostedBlock_t(m_block_sizes, gs2, kalypsso::get_shift<dim>(-2), "Ug", ncons, 0);
  m_Ug_mg =
    DataArrayGhostedBlock_t(m_block_sizes, gs2, kalypsso::get_shift<dim>(-2), "Ug_mg", ncons, 0);
  m_Qg = DataArrayGhostedBlock_t(m_block_sizes, gs2, kalypsso::get_shift<dim>(-2), "Qg", nprim, 0);
  m_Sx = DataArrayGhostedBlock_t(m_block_sizes, gs1, kalypsso::get_shift<dim>(-1), "Sx", nprim, 0);
  m_Sy = DataArrayGhostedBlock_t(m_block_sizes, gs1, kalypsso::get_shift<dim>(-1), "Sy", nprim, 0);
  m_Sz = DataArrayGhostedBlock_t(m_block_sizes, gs1, kalypsso::get_shift<dim>(-1), "Sz", nprim, 0);
  if (m_opt.time_order == 2)
    m_U1 = DataArrayBlock_t("U1", m_block_sizes, ncons, 0);
  const char * axis[3] = { "x", "y", "z" };
  for (size_t d = 0; d < dim; ++d)
  {
    const auto fs = kalypsso::get_flux_block_sizes<dim>(m_block_sizes, d);
    m_FluxesL[d] = DataArrayBlock_t(std::string("FluxesL_") + axis[d], fs, ncons, 0);
    if (m_physics->nonconservative())
      m_FluxesR[d] = DataArrayBlock_t(std::string("FluxesR_") + axis[d], fs, ncons, 0);
  }
  if (m_opt.gru)
  {
    if (m_physics->gru_colour() < 0)
      throw std::runtime_error("simulation.gru_enabled = 1: the model " + m_model +
                               " has no physics/" + m_model + "/gru.py (GRU scheme)");
    m_gru_sampler.omega = m_opt.gru_omega0;
    m_gru_sampler.omega_amr = m_opt.gru_omega0_amr;
    for (size_t d = 0; d < dim; ++d)
      m_GruFaces[d] = DataArrayBlock_t(std::string("GruFaces_") + axis[d],
                                       kalypsso::get_flux_block_sizes<dim>(m_block_sizes, d),
                                       gru::NFACE,
                                       0);
    m_GruWork = DataArrayBlock_t("GruWork", m_block_sizes, gru::NWORK, 0);
    m_GruOffsets = DataArrayBlock_t("GruOffsets", m_block_sizes, int(dim), 0);
  }

  if (settings.getInteger("run", "restart_enabled", 0))
    init_restart();
  else
    init_condition();

  this->compute_dt();

  if (par_env.rank() == 0)
  {
    KALYPSSO_INFO("================================================");
    KALYPSSO_INFO("Solver is {}", this->solver_name());
    KALYPSSO_INFO("Physics is {}", python::physics_directory());
    KALYPSSO_INFO("Initial condition is {}", settings.getString("physics", "initial_condition", "none"));
    KALYPSSO_INFO("Boundary condition is {}", settings.getString("physics", "boundary_condition", "neuman"));
    KALYPSSO_INFO("================================================");
    params.print();
    if (m_opt.gru)
      KALYPSSO_INFO("Scheme is GRU (all-regime, sharp colour {}), first order",
                    cons_names()[m_physics->gru_colour()]);
    if (m_opt.gru_forced_order)
      KALYPSSO_WARN(
        "simulation.gru_enabled = 1: the GRU scheme is first order, simulation.space_order and "
        "time_order are set to 1");
    if (m_opt.space_order == 2 and m_opt.time_order == 1)
      KALYPSSO_WARN("simulation.space_order = 2 with simulation.time_order = 1: forward Euler is anti-diffusive "
                    "with the MUSCL reconstruction, only the limiter holds it (oscillations at the scale of the "
                    "cells on long runs); use time_order = 2");
  }
} // Simulation::Simulation

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::init_condition()
{
  constexpr bool do_reset_ghosts = true;
  update_mesh(do_reset_ghosts);
  resize_solver_data();

  auto apply_ic = [&]() { m_physics->initial_condition(mesh_context(), m_U); };
  apply_ic();

  // refinement up to level_max: one AMR cycle per level, then the initial condition again on the
  // new octants
  for (int level = m_params.level_min; level < m_params.level_max; ++level)
  {
    do_amr_cycle();
    apply_ic();
  }
  Kokkos::deep_copy(m_U2.logical_view(), m_U.logical_view());

#ifdef KALYPSSO_CORE_USE_MPI
  do_load_balancing();
#endif
} // init_condition

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::init_restart()
{
#ifdef KALYPSSO_CORE_USE_HDF5
  const std::string outputDir = m_config_map.getString("output", "outputDir", ".");
  const std::string prefix = m_config_map.getString("run", "restart_filename", "");
  const std::string hdf5_filename = outputDir + "/" + prefix + ".h5";
  const std::string p4est_filename = outputDir + "/" + prefix + ".p4est";
  if (not kalypsso::file_exists(hdf5_filename) or not kalypsso::file_exists(p4est_filename))
    throw std::runtime_error("restart files " + hdf5_filename + " and " + p4est_filename + " do not exist");

  m_amr_mesh->create_p4est_resources_from_file(m_par_env, m_config_map, p4est_filename.c_str());
  update_mesh(true);
  resize_solver_data();

  auto reader = kalypsso::HDF5_Xdmf_Reader<dim, device_t>(m_par_env, m_config_map, m_mesh_map);
  reader.open(hdf5_filename);
  reader.read_scalar_attribute("run", "time", m_t);
  reader.read_scalar_attribute("run", "iteration", m_iteration);
  begin_time() = m_t;
  const auto names = m_physics->cons_names();
  for (int ivar = 0; ivar < m_physics->ncons(); ++ivar)
    reader.read_quadrant_attribute(m_Uhost, ivar, names[ivar], 0, m_Uhost.num_quadrants());
  reader.close();
  Kokkos::deep_copy(m_U.logical_view(), m_Uhost.logical_view());
  Kokkos::deep_copy(m_U2.logical_view(), m_Uhost.logical_view());
#else
  Kokkos::abort("Restart is only available with HDF5.");
#endif
} // init_restart

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::update_mesh(bool reset_p4est_ghost)
{
  if (reset_p4est_ghost)
    m_amr_mesh->reset_ghost();
  m_mesh_map->compute_outside_quad_info(m_amr_mesh->forest(), m_amr_mesh->ghost());
  m_mesh_map->update_hashmap(m_amr_mesh->forest(), m_amr_mesh->ghost(), true);
  m_mesh_map->update_mirror_orchard_keys(m_amr_mesh->ghost());
  m_mesh_map->update_amr_mesh_info(m_amr_mesh->forest(), m_amr_mesh->ghost());
  m_mesh_map->update_conformal_status();

  // local index of the mirror octants (octants that are MPI ghosts of other ranks)
  auto       mirror_keys = m_mesh_map->mirror_orchard_keys();
  auto       hashmap = m_mesh_map->hashmap();
  const auto num_mirrors = static_cast<int32_t>(mirror_keys.extent(0));
  m_mirror_ids = Kokkos::View<int32_t *, device_t>("mirror_ids", num_mirrors);
  auto ids = m_mirror_ids;
  Kokkos::parallel_for(
    "canop::mirror_ids", Kokkos::RangePolicy<ExecutionSpace>(0, num_mirrors), KOKKOS_LAMBDA(int32_t i) {
      ids(i) = kalypsso::key_to_value(mirror_keys(i), hashmap).second;
    });
} // update_mesh

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::resize_solver_data()
{
  const auto n = m_mesh_map->get_amr_mesh_info().local_num_quadrants_total();
  m_U.resize(n);
  m_U2.resize(n);
  resize_auxiliary_data();
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::resize_auxiliary_data()
{
  const auto info = m_mesh_map->get_amr_mesh_info();
  const auto num_owned = info.local_num_quadrants();
  const auto num_ghosts = m_amr_mesh->local_num_ghosts();
  const auto num_mirrors = m_amr_mesh->local_num_mirrors();
  m_Uhost.resize(info.local_num_quadrants_total());
  m_Ug.resize(num_owned + num_ghosts);
  m_Ug_mg.resize(num_mirrors + num_ghosts);
  m_Qg.resize(num_owned + num_ghosts);
  m_Sx.resize(num_owned + num_ghosts);
  m_Sy.resize(num_owned + num_ghosts);
  m_Sz.resize(dim == 3 ? num_owned + num_ghosts : 0);
  if (m_opt.time_order == 2)
    m_U1.resize(info.local_num_quadrants_total());
  for (size_t d = 0; d < dim; ++d)
  {
    m_FluxesL[d].resize(num_owned + num_ghosts);
    if (m_physics->nonconservative())
      m_FluxesR[d].resize(num_owned + num_ghosts);
  }
  if (m_opt.gru)
  {
    for (size_t d = 0; d < dim; ++d)
      m_GruFaces[d].resize(num_owned + num_ghosts);
    m_GruWork.resize(num_owned);
    gru_update_coarser();
  }
  // the physics keeps the geometry of the mesh
  m_physics->update_mesh(mesh_context());
}

template <size_t dim, typename device_t>
MeshContext<dim, device_t>
Simulation<dim, device_t>::mesh_context(bool with_mesh) const
{
  MeshContext<dim, device_t> m;
  m.brick_sizes = m_brick_sizes;
  m.periodic = m_is_brick_periodic;
  m.scaling = m_scaling_factor;
  m.domain = m_domain;
  m.bx = int(m_block_sizes[IX]);
  m.level_min = m_params.level_min;
  m.level_max = m_params.level_max;
  if (with_mesh)
  {
    m.keys = m_mesh_map->orchard_keys();
    m.hashmap = m_mesh_map->hashmap();
    m.info = m_mesh_map->get_amr_mesh_info();
    m.num_ghosts = m_amr_mesh->local_num_ghosts();
  }
  return m;
}

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::synchronize_mpi_ghost_data([[maybe_unused]] DataArrayBlock_t data)
{
#ifdef KALYPSSO_CORE_USE_MPI
  m_mesh_ghosts_exchanger.exchange(data);
#endif
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::fill_boundaries(DataArrayBlock_t data)
{
  m_physics->fill_boundaries(data);
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::fill_ghosted_cons(DataArrayBlock_t data, bool with_mpi_ghosts)
{
  const auto info = m_mesh_map->get_amr_mesh_info();
  const auto num_owned = info.local_num_quadrants();

  // ghost layers of the owned blocks from the neighbor octants (kalypsso-core)
  kalypsso::FillBlockGhostCellsFunctor<dim, device_t>::apply(m_config_map,
                                                             m_mesh_map->hashmap(),
                                                             m_mesh_map->orchard_keys(),
                                                             num_owned,
                                                             0,
                                                             num_owned,
                                                             data,
                                                             m_Ug,
                                                             m_brick_sizes,
                                                             m_is_brick_periodic);

  if (with_mpi_ghosts)
    exchange_ghosted();
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::exchange_ghosted()
{
#ifdef KALYPSSO_CORE_USE_MPI
  const auto num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();
  const auto num_ghosts = m_amr_mesh->local_num_ghosts();
  const auto num_mirrors = m_amr_mesh->local_num_mirrors();
  const auto block_len = m_Ug.flat_view().extent(0) / std::max<size_t>(1, m_Ug.data().num_quadrants());
  if (m_par_env.nRanks() > 1 and block_len > 0)
  {
    // the ghosted blocks of the MPI ghost octants are those of the mirror octants of their owner:
    // gather the ghosted blocks of the mirror octants, exchange, scatter into the MPI ghosts
    auto src = m_Ug.flat_view();
    auto mg = m_Ug_mg.flat_view();
    auto ids = m_mirror_ids;
    Kokkos::parallel_for(
      "canop::gather_mirrors",
      Kokkos::RangePolicy<ExecutionSpace>(0, num_mirrors * block_len),
      KOKKOS_LAMBDA(size_t i) {
        const size_t m = i / block_len;
        mg(i) = src(ids(m) * block_len + i - m * block_len);
      });
    m_mesh_ghosts_exchanger.exchange_inplace(m_Ug_mg);
    auto range_in = std::pair<size_t, size_t>(num_mirrors * block_len, (num_mirrors + num_ghosts) * block_len);
    auto range_out = std::pair<size_t, size_t>(num_owned * block_len, (num_owned + num_ghosts) * block_len);
    Kokkos::deep_copy(Kokkos::subview(src, range_out), Kokkos::subview(mg, range_in));
  }
#endif
}

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::do_amr_cycle()
{
  synchronize_mpi_ghost_data(m_U);
  fill_boundaries(m_U);
  m_amr_context.resize_amrflags(m_mesh_map->get_amr_mesh_info().local_num_quadrants());
  mark_cells();
  adapt_mesh_and_remap();
  resize_auxiliary_data();
  SolverBase::do_amr_cycle();
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::mark_cells()
{
  m_amr_context.reset_amrflags();
  fill_ghosted_cons(m_U, false);
  const auto num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();
  if (m_physics->refine_needs_primitive())
    m_physics->cons_to_prim(m_Ug, m_Qg, num_owned);
  m_physics->refine_flags(mesh_context(), m_Ug, m_Qg, m_amr_context.m_amrflags_d);
  Kokkos::deep_copy(m_amr_context.m_amrflags_h, m_amr_context.m_amrflags_d);
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::adapt_mesh_and_remap()
{
  auto hashmap_before = m_mesh_map->hashmap_clone();
  const auto changed = m_amr_context.adapt_mesh(m_amr_mesh->forest());
  update_mesh(changed);

  auto keys_old = m_mesh_map->orchard_keys_clone();
  m_mesh_map->update_orchard_keys(m_amr_mesh->forest(), m_amr_mesh->ghost());
  kalypsso::UserDataRemapper<dim, device_t> remapper(hashmap_before,
                                                     m_mesh_map->orchard_keys(),
                                                     keys_old,
                                                     m_mesh_map->get_amr_mesh_info().local_num_quadrants(),
                                                     m_block_sizes,
                                                     m_config_map);
  ExecutionSpace exec_space;
  const auto     n = m_mesh_map->get_amr_mesh_info().local_num_quadrants_total();
  m_U2.resize(n);
  remapper.remap_block_data(exec_space, m_U, m_U2);
  if (m_opt.gru)
    gru_remap(hashmap_before);
  kalypsso::my_swap(m_U, m_U2);
  m_U2.resize(n);
  Kokkos::deep_copy(exec_space, m_U2.logical_view(), m_U.logical_view());
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::do_load_balancing()
{
#ifdef KALYPSSO_CORE_USE_MPI
  if (m_par_env.nRanks() > 1)
  {
    kalypsso::MeshPartitioner<dim, device_t> partitioner(m_config_map, m_par_env);
    partitioner.partition_mesh(m_amr_mesh->forest());
    partitioner.repartition_userdata(m_U, m_U2);
    update_mesh(true);
    resize_solver_data();
    kalypsso::my_swap(m_U, m_U2);
    Kokkos::deep_copy(m_U2.logical_view(), m_U.logical_view());
  }
#endif
}

// =============================================================================
template <size_t dim, typename device_t>
real_t
Simulation<dim, device_t>::compute_dt_local()
{
  // the states of the cells outside the domain (boundary conditions) limit the time step too
  synchronize_mpi_ghost_data(m_U);
  fill_boundaries(m_U);
  const real_t invdt = m_physics->max_inv_dt(m_U);
  if (invdt <= 0)
    return m_tEnd;
  return m_opt.cfl / invdt;
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::euler_stage(DataArrayBlock_t Uin, DataArrayBlock_t Uout, real_t dt)
{
  const auto info = m_mesh_map->get_amr_mesh_info();
  const auto num_owned = info.local_num_quadrants();
  const auto num_all = num_owned + m_amr_mesh->local_num_ghosts();

  synchronize_mpi_ghost_data(Uin);
  fill_boundaries(Uin);
  fill_ghosted_cons(Uin, true);

  m_physics->cons_to_prim(m_Ug, m_Qg, num_all);
  SlopesFunctor<dim, device_t>::apply(
    m_Qg, m_Sx, m_Sy, m_Sz, num_all, m_opt.limiter, m_opt.space_order == 2);

  // fluxes of every direction (boundary faces with the boundary conditions)
  const auto       mesh = mesh_context();
  DataArrayGhostedBlock_t const slopes[3] = { m_Sx, m_Sy, m_Sz };
  DataArrayBlock_t fluxes_right[3]; // conservative model: the right flux is the left one
  for (size_t dir = 0; dir < dim; ++dir)
  {
    fluxes_right[dir] = m_physics->nonconservative() ? m_FluxesR[dir] : m_FluxesL[dir];
    m_physics->fluxes(mesh, int(dir), m_Ug, m_Qg, slopes, m_FluxesL[dir], fluxes_right[dir], dt);
  }

  // Uout = Uin + the differences of the fluxes
  Kokkos::deep_copy(Uout.logical_view(), Uin.logical_view());
  const UpdateFunctor<dim, device_t> update{
    typename KernelTypes<dim, device_t>::StencilHelper_t(
      m_mesh_map->hashmap(), m_mesh_map->orchard_keys(), Uin.block_size(), m_brick_sizes, m_is_brick_periodic),
    m_mesh_map->orchard_keys(),
    m_mesh_map->conformal_status(),
    Uout,
    { m_FluxesL[0], m_FluxesL[1], m_FluxesL[2] },
    { fluxes_right[0], fluxes_right[1], fluxes_right[2] },
    to_icoord<dim>(m_block_sizes),
    m_physics->ncons()
  };
  UpdateFunctor<dim, device_t>::apply(update, num_owned);

  // rate sources (gravity) of the state at the beginning of the stage
  m_physics->sources(Uin, Uout, num_owned, dt);
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::time_step(real_t dt)
{
  if (m_opt.gru)
  {
    gru_time_step(dt);
    return;
  }

  const auto num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();

  if (m_opt.time_order == 2)
  {
    // Runge-Kutta of order 2 (SSP, Heun): U1 = U + dt L(U), U2 = U1 + dt L(U1), (U + U2) / 2
    euler_stage(m_U, m_U1, dt);
    euler_stage(m_U1, m_U2, dt);
    RungeKutta2Functor<dim, device_t>::apply(m_U, m_U2, num_owned);
  }
  else
    euler_stage(m_U, m_U2, dt);

  // instantaneous relaxations (7-equation model), after the time step
  m_physics->relaxations(m_U, m_U2, num_owned, dt);

  Kokkos::deep_copy(m_U.logical_view(), m_U2.logical_view());
}

// =============================================================================
// GRU scheme (simulation.gru_enabled, scheme/GRU.h)
// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::gru_time_step(real_t dt)
{
  const auto   num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();
  const auto   num_all = num_owned + m_amr_mesh->local_num_ghosts();
  const real_t omega = m_gru_sampler.next();

  // ghost cells: with gravity, those copied from a coarser neighbor get the hydrostatic pressure of
  // their position before the blocks of the MPI ghost octants are exchanged
  synchronize_mpi_ghost_data(m_U);
  fill_boundaries(m_U);
  fill_ghosted_cons(m_U, false);
  m_physics->gru_ghosts(m_Ug, m_gru_coarser, num_owned);
  exchange_ghosted();
  m_physics->cons_to_prim(m_Ug, m_Qg, num_all);

  // interface states of every face (boundary faces with the boundary conditions)
  const auto mesh = mesh_context();
  for (size_t dir = 0; dir < dim; ++dir)
    m_physics->gru_faces(mesh, int(dir), m_Qg, m_GruFaces[dir]);

  // upwind transport, with the draw at the material interface
  Kokkos::deep_copy(m_U2.logical_view(), m_U.logical_view());
  const gru::UpdateFunctor<dim, device_t> update{
    typename KernelTypes<dim, device_t>::StencilHelper_t(m_mesh_map->hashmap(),
                                                         m_mesh_map->orchard_keys(),
                                                         m_U.block_size(),
                                                         m_brick_sizes,
                                                         m_is_brick_periodic),
    m_mesh_map->orchard_keys(),
    m_mesh_map->conformal_status(),
    m_Ug,
    { m_GruFaces[0], m_GruFaces[1], m_GruFaces[2] },
    m_U2,
    m_GruWork,
    to_icoord<dim>(m_block_sizes),
    m_physics->ncons(),
    m_physics->gru_colour(),
    m_scaling_factor,
    dt,
    omega
  };
  gru::UpdateFunctor<dim, device_t>::apply(update, num_owned);

  // sharp colour, transport of the colour, pressure work and gravity
  m_physics->gru_finish(m_U, m_U2, m_GruWork, num_owned);

  m_physics->relaxations(m_U, m_U2, num_owned, dt);
  Kokkos::deep_copy(m_U.logical_view(), m_U2.logical_view());
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::gru_update_coarser()
{
  const auto num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();
  m_gru_coarser = Kokkos::View<int32_t *, device_t>("gru_coarser", num_owned);
  auto coarser = m_gru_coarser;
  auto status = m_mesh_map->conformal_status();
  Kokkos::parallel_for(
    "canop::gru::coarser",
    Kokkos::RangePolicy<ExecutionSpace>(0, num_owned),
    KOKKOS_LAMBDA(int32_t i) {
      using cfs = kalypsso::conformal_face_status_t<dim>;
      const auto st = status(i);
      uint8_t    s[6] = {
        cfs::face_xmin(st), cfs::face_xmax(st), cfs::face_ymin(st), cfs::face_ymax(st), 0, 0
      };
      if constexpr (dim == 3)
      {
        s[4] = cfs::face_zmin(st);
        s[5] = cfs::face_zmax(st);
      }
      int mask = 0;
      for (int face = 0; face < 2 * int(dim); ++face)
        if (s[face] == kalypsso::conformal_neighbor_status::NEIGHBOR_IS_COARSER)
          mask |= 1 << face;
      coarser(i) = mask;
    });
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::gru_remap(amr_hashmap_t hashmap_before)
{
  const auto info = m_mesh_map->get_amr_mesh_info();
  const auto num_owned = info.local_num_quadrants();
  m_GruOffsets.resize(info.local_num_quadrants_total());
  Kokkos::deep_copy(m_GruOffsets.logical_view(), real_t(0));
  const gru::RemapFunctor<dim, device_t> remap{ m_U,
                                                m_U2,
                                                m_GruOffsets,
                                                hashmap_before,
                                                m_mesh_map->orchard_keys(),
                                                to_icoord<dim>(m_block_sizes),
                                                m_physics->ncons(),
                                                m_physics->gru_colour(),
                                                m_scaling_factor,
                                                m_opt.gru_coarsen,
                                                m_gru_sampler.next_amr() };
  gru::RemapFunctor<dim, device_t>::apply(remap, num_owned);
  // with gravity, the moved states get the hydrostatic pressure of their new position
  m_physics->gru_shift(m_U2, m_GruOffsets, num_owned);
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::next_iteration_impl()
{
  if (should_do_amr_cycle())
    do_amr_cycle();

  if (should_do_load_balancing())
    do_load_balancing();

  if (m_output_params.enable_output)
  {
    if (should_do_checkpoint())
    {
      save_mesh();
      this->m_times_saved_restart++;
      save_solution(not should_save_solution());
    }
    else if (should_save_solution())
    {
      KALYPSSO_INFO("Output results at time t={} step={} dt={}", m_t, m_iteration, m_dt);
      save_solution(false);
    }
  }

  if (should_print_monitoring_info())
    print_monitoring_info();

  compute_dt();

  if (m_iteration % m_nlog == 0)
    KALYPSSO_INFO("time step={:07d} (dt={:10.8f} t={:10.8f})", m_iteration, m_dt, m_t);

  time_step(m_dt);

  m_total_num_cell_updates +=
    static_cast<uint64_t>(m_mesh_map->get_amr_mesh_info().local_num_quadrants() * m_U.num_cells());
}

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::save_mesh()
{
  const std::string outputDir = m_config_map.getString("output", "outputDir", ".");
  this->template save_p4est_mesh<dim>(outputDir + "/" + this->output_basename() + ".p4est",
                                      m_amr_mesh->forest());
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::save_solution_impl([[maybe_unused]] bool pure_checkpoint)
{
#ifdef KALYPSSO_CORE_USE_HDF5
  if (not m_output_params.hdf5_enabled)
    return;

  const auto        info = m_mesh_map->get_amr_mesh_info();
  const auto        num_owned = static_cast<int64_t>(info.local_num_quadrants());
  const std::string outputDir = m_config_map.getString("output", "outputDir", "./");

  // derived fields requested in io.write_variables (conservative variables are always written)
  const auto requested = m_config_map.getStringVector("output", "write_variables", std::vector<std::string>{});
  const auto cons = m_physics->cons_names();
  const auto fields = m_physics->field_names(); // the conservative variables, then the others
  std::vector<int>         ids;
  std::vector<std::string> names;
  if (not pure_checkpoint)
    for (size_t k = cons.size(); k < fields.size(); ++k)
      if (kalypsso::is_present(requested, fields[k]))
      {
        ids.push_back(static_cast<int>(k));
        names.push_back(fields[k]);
      }

  Kokkos::deep_copy(m_Uhost.logical_view(), m_U.logical_view());
  m_hdf5_writer->set_block_mode();
  m_hdf5_writer->update_mesh_info();
  m_hdf5_writer->open(this->output_basename(), outputDir);
  m_hdf5_writer->write_header(m_t);
  m_hdf5_writer->write_amr_metadata(m_mesh_map->orchard_keys_host());
  m_hdf5_writer->write_scalar_attribute("run", "time", m_t);
  m_hdf5_writer->write_scalar_attribute("run", "iteration", m_iteration);
  // parameters read during the run, as an ini file (Settings::str)
  m_hdf5_writer->write_scalar_attribute("canop", "settings", m_settings.str());
  for (int ivar = 0; ivar < m_physics->ncons(); ++ivar)
    m_hdf5_writer->write_quadrant_attribute(m_Uhost, ivar, cons[ivar], 0, num_owned);

  if (not ids.empty())
  {
    DataArrayBlock_t values("fields", m_block_sizes, static_cast<int>(ids.size()), info.local_num_quadrants_total());
    DataArrayBlock_t Q("primitive", m_block_sizes, m_physics->nprim(), info.local_num_quadrants_total());
    m_physics->cons_to_prim_blocks(m_U, Q, num_owned);
    m_physics->output_fields(m_U, Q, values, num_owned, ids);
    auto values_h = DataArrayBlock_t::create_host_mirror_view_and_copy(values);
    for (size_t k = 0; k < ids.size(); ++k)
      m_hdf5_writer->write_quadrant_attribute(values_h, static_cast<int>(k), names[k], 0, num_owned);
  }

  m_hdf5_writer->write_footer();
  m_hdf5_writer->close();
#endif
}

// =============================================================================
template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::print_monitoring_info()
{
  auto monitor = kalypsso::AMRMeshMonitoring<dim, device_t>(m_config_map);
  monitor.print_level_info(m_par_env, *m_mesh_map);
}

template <size_t dim, typename device_t>
void
Simulation<dim, device_t>::print_monitoring_info_final()
{
  print_monitoring_info();
  m_profiling_mgr.print_timings();
  uint64_t cell_updates = m_total_num_cell_updates;
#ifdef KALYPSSO_CORE_USE_MPI
  m_par_env.comm().template MPI_Allreduce<kalypsso::MpiComm::SUM>(&m_total_num_cell_updates, &cell_updates, 1);
#endif
  auto total_time = m_profiling_mgr.total_time();
  if (total_time.has_value())
    KALYPSSO_INFO("Total number of Mcell-updates/s : {:10.2f}\n",
                  static_cast<double>(cell_updates) / total_time.value() * 1e-6);
}

template <size_t dim, typename device_t>
std::vector<double>
Simulation<dim, device_t>::volume_integrals()
{
  const auto num_owned = m_mesh_map->get_amr_mesh_info().local_num_quadrants();
  const auto ncells = m_U.num_cells();
  const int  bx = m_block_sizes[IX];
  const auto scaling = m_scaling_factor;
  auto       keys = m_mesh_map->orchard_keys();
  auto       U = m_U;
  const int           ncons = m_physics->ncons();
  std::vector<double> res(ncons, 0.0);
  for (int ivar = 0; ivar < ncons; ++ivar)
  {
    double sum = 0;
    Kokkos::parallel_reduce(
      "canop::volume_integral",
      Kokkos::RangePolicy<ExecutionSpace>(0, num_owned * ncells),
      KOKKOS_LAMBDA(int32_t index, double & s) {
        const int32_t iOct = index / ncells;
        const real_t  dx = cell_length<dim>(keys, iOct, bx, scaling);
        real_t        dV = dx;
        for (size_t d = 1; d < dim; ++d)
          dV *= dx;
        s += U(index - iOct * ncells, ivar, iOct) * dV;
      },
      sum);
#ifdef KALYPSSO_CORE_USE_MPI
    double total = 0;
    m_par_env.comm().template MPI_Allreduce<kalypsso::MpiComm::SUM>(&sum, &total, 1);
    sum = total;
#endif
    res[ivar] = sum;
  }
  return res;
}

} // namespace canop

#endif // CANOP_SIMULATION_IMPL_H_
