// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file canoP.cpp
 * \brief canoP main: finite volume solver with the monofluid, bifluid5eq and bifluid7eq models.
 *
 * Usage (as canoP-legacy): mpirun -np 4 ./canoP_2d settings.ini
 *                      or: mpirun -np 4 ./canoP_2d --ini settings.ini
 *                          ./canoP_2d --list     (available options of each model)
 */
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/HydroParams.h>
#include <kalypsso/core/OutputParams.h>
#include <kalypsso/core/cmdline_utils.h>
#include <kalypsso/core/kalypsso_core_git_info.h>
#include <kalypsso/core/kalypsso_core_build_info.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>
#include <kalypsso/utils/config/ConfigMap.h>
#include <kalypsso/utils/log/kalypsso_log.h>

#include <settings/LegacySettings.h>
#include <settings/Settings.h>
#include <SolverFiniteVolume.h>
#ifdef CANOP_ENABLE_PYKOKKOS
#  include <physics/PythonInterpreter.h>
#endif
#include <init/BoundaryConditions.h>
#include <init/InitialConditions.h>
#include <models/Monofluid.h>
#include <models/Bifluid5eq.h>
#include <models/Bifluid7eq.h>

#ifndef CANOP_DIM
#  define CANOP_DIM 2
#endif

namespace canop
{

using kalypsso::spdlog_mpi_rank; // used by the KALYPSSO_INFO macro

template <size_t dim, typename Model>
void
run_simulation(kalypsso::ParallelEnv const & par_env, Settings const & settings)
{
  using device_t = kalypsso::DefaultDevice;
  kalypsso::HydroParams params(settings.config_map());

  auto solver = std::make_unique<SolverFiniteVolume<dim, Model, device_t>>(par_env, params, settings);

  // every parameter is read: record and parameters of the input file never read
  if (par_env.rank() == 0)
  {
    KALYPSSO_INFO("Parameters of the run:\n{}", settings.str());
    for (auto const & key : settings.unused())
      KALYPSSO_WARN("parameter {} of the input file is not used by canoP", key);
  }

  solver->profiling_mgr().get_whole_region().start();

  const bool check = settings.getBool("diagnostic", "conservativity_checks", true);
  const auto integrals_begin = check ? solver->volume_integrals() : std::vector<double>{};

  solver->run();

  const auto output_params = kalypsso::OutputParams(settings.config_map());
  if (output_params.nOutput != 0)
  {
    solver->save_solution(false);
    solver->save_mesh();
  }

  solver->profiling_mgr().get_whole_region().stop();

  if (check)
  {
    const auto integrals_end = solver->volume_integrals();
    const auto names = cons_names<Model>();
    if (par_env.rank() == 0)
    {
      KALYPSSO_INFO("Volume integrals of the conservative variables (begin, end, relative change):");
      for (size_t i = 0; i < names.size(); ++i)
      {
        const double ref = std::abs(integrals_begin[i]) > 0 ? std::abs(integrals_begin[i]) : 1.0;
        KALYPSSO_INFO("  {:>6} {: .10e} {: .10e} {: .3e}",
                      names[i],
                      integrals_begin[i],
                      integrals_end[i],
                      (integrals_end[i] - integrals_begin[i]) / ref);
      }
    }
  }

  KALYPSSO_INFO("final time is {:010.6f}\n", solver->current_time());
  solver->print_monitoring_info_final();
}

template <typename E, size_t N, typename Pred>
std::string
names(Named<E> const (&table)[N], Pred const & supported)
{
  std::string res;
  for (auto const & n : table)
    if (supported(n.value))
      res += std::string(res.empty() ? "" : ", ") + n.name;
  return res;
}

std::string
join(std::vector<std::string> const & v)
{
  std::string res;
  for (auto const & s : v)
    res += (res.empty() ? "" : ", ") + s;
  return res;
}

//! available options of a model (canoP-legacy callback "list")
template <size_t dim, typename Model>
void
list_options(std::ostream & os)
{
  std::vector<std::string> refine_names;
  for (auto const & c : refine_criteria<Model>())
    refine_names.push_back(c.first);
  os << "simulation.model = " << Model::NAME << "\n"
     << "  callback.hydrodynamics_flux: "
     << names(HYPERBOLIC_FLUXES, [](HyperbolicFlux f) { return Model::supports(f); }) << "\n"
     << "  callback.initial_condition: "
     << names(INITIAL_CONDITIONS, [](InitialCondition c) { return has_initial_condition<Model>(c); }) << "\n"
     << "  callback.boundary_condition: "
     << names(BOUNDARY_CONDITIONS, [](BoundaryCondition c) { return has_boundary_condition<Model>(c); }) << "\n"
     << "  callback.refine_condition: " << join(refine_names) << "\n"
     << "  io.write_variables: " << join(field_names<Model>()) << "\n";
}

void
list_options(std::ostream & os)
{
  const auto all = [](auto) { return true; };
  os << "Options of canoP (" << CANOP_DIM << "D), see settings/ for examples:\n"
     << "  simulation.space_order: 1, 2 (MUSCL)\n"
     << "  simulation.time_order: 1 (Euler), 2 (Runge-Kutta 2, SSP)\n"
#ifdef CANOP_ENABLE_PYKOKKOS
     << "  simulation.physics: cpp, pykokkos (kernels of python/canop/pykokkos)\n"
#else
     << "  simulation.physics: cpp (pykokkos: CMake option CANOP_ENABLE_PYKOKKOS)\n"
#endif
     << "  callback.scalar_limiter: " << names(LIMITERS, all) << "\n"
     << "  callback.viscosity_flux, callback.conductivity_flux: " << names(DIFFUSION_FLUXES, all) << "\n"
     << "  callback.gravity_term, callback.pressure_relaxation_term, callback.velocity_relaxation_term: "
     << names(SOURCE_TERMS, all) << "\n";
  list_options<CANOP_DIM, Monofluid<CANOP_DIM>>(os);
  list_options<CANOP_DIM, Bifluid5eq<CANOP_DIM>>(os);
  list_options<CANOP_DIM, Bifluid7eq<CANOP_DIM>>(os);
}

} // namespace canop

int
main(int argc, char * argv[])
{
  int status = EXIT_SUCCESS;
  {
    kalypsso::ParallelEnv par_env(argc, argv);

#ifdef KALYPSSO_CORE_USE_SPDLOG
    kalypsso::kalypsso_spdlog_config(argc, argv, par_env.rank(), par_env.size());
#endif

    if (kalypsso::cmdline_arg_exists(argv, argv + argc, "--version"))
    {
      if (par_env.rank() == 0)
      {
        kalypsso::GitRevisionInfo::print();
        kalypsso::BuildInfo::print();
      }
      return EXIT_SUCCESS;
    }
    if (kalypsso::cmdline_arg_exists(argv, argv + argc, "--list"))
    {
      if (par_env.rank() == 0)
        canop::list_options(std::cout);
      return EXIT_SUCCESS;
    }
    if (kalypsso::cmdline_arg_exists(argv, argv + argc, "--help") or argc < 2)
    {
      if (par_env.rank() == 0)
        std::cout << "Usage: mpirun -np 4 ./canoP_" << CANOP_DIM << "d settings.ini\n"
                  << "       ./canoP_" << CANOP_DIM << "d --list   (available options)\n";
      return argc < 2 ? EXIT_FAILURE : EXIT_SUCCESS;
    }

    std::string input_filename = kalypsso::cmdline_get_string(argv, argv + argc, "--ini");
    if (input_filename.empty())
      input_filename = argv[1];

    // the errors of the settings are the same on every rank: report them once and stop
    try
    {
      kalypsso::ConfigMap config_map = kalypsso::broadcast_parameters(input_filename);
      canop::Settings     settings(config_map);
      canop::translate_legacy_settings(settings, CANOP_DIM);

      const auto       model = settings.getString("simulation", "model", "monofluid");
      constexpr size_t dim = CANOP_DIM;
      if (model == "monofluid")
        canop::run_simulation<dim, canop::Monofluid<dim>>(par_env, settings);
      else if (model == "bifluid5eq")
        canop::run_simulation<dim, canop::Bifluid5eq<dim>>(par_env, settings);
      else if (model == "bifluid7eq")
        canop::run_simulation<dim, canop::Bifluid7eq<dim>>(par_env, settings);
      else
        throw std::runtime_error("simulation.model = " + model +
                                 " is unknown (valid values: monofluid, bifluid5eq, bifluid7eq)");
    }
    catch (std::exception const & e)
    {
      if (par_env.rank() == 0)
        std::cerr << "canoP: error: " << e.what() << "\n";
      status = EXIT_FAILURE;
    }
#ifdef CANOP_ENABLE_PYKOKKOS
    // the interpreter of the physics written with pykokkos, before Kokkos::finalize (par_env)
    canop::python::finalize();
#endif
  }
  return status;
}
