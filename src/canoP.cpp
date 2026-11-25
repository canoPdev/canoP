// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file canoP.cpp
 * \brief Entry point of the executables `canoP_2d` and `canoP_3d`.
 *
 * Usage:
 * \code{.sh}
 * mpirun -np 4 ./canoP_2d settings.ini
 * mpirun -np 4 ./canoP_2d --ini settings.ini
 * ./canoP_2d --list
 * ./canoP_2d --version
 * \endcode
 *
 * The input file is parsed, translated into the parameters of kalypsso-core
 * (to_kalypsso_settings()) and the simulation runs up to its final time. `--list` prints the
 * options of every model of `physics/` with their valid values, `--version` the git revision and
 * the build information.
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

#include <settings/KalypssoSettings.h>
#include <settings/Settings.h>
#include <Simulation_impl.h>
#include <python/PythonInterpreter.h>

#ifndef CANOP_DIM
#  define CANOP_DIM 2
#endif

namespace canop
{

using kalypsso::spdlog_mpi_rank; // used by the KALYPSSO_INFO macro

/**
 * \brief Run a simulation in dimension dim.
 *
 * Logs the parameters read and warns about the keys of the input file that are never used, runs
 * the time loop, writes the final output and its mesh (when outputs are enabled) and, unless
 * `diagnostic.conservativity_checks = false`, logs the relative change of the volume integral of
 * each conservative variable over the run.
 */
template <size_t dim>
void
run_simulation(kalypsso::ParallelEnv const & par_env, Settings const & settings)
{
  using device_t = kalypsso::DefaultDevice;
  kalypsso::HydroParams params(settings.config_map());

  auto solver = std::make_unique<Simulation<dim, device_t>>(par_env, params, settings);

  // the constructor has read every parameter: log them and the keys never read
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
    const auto names = solver->cons_names();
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

//! Comma-separated names of a table of option values.
template <typename E, size_t N>
std::string
names(Named<E> const (&table)[N])
{
  std::string res;
  for (auto const & n : table)
    res += std::string(res.empty() ? "" : ", ") + n.name;
  return res;
}

//! Comma-separated list of strings.
std::string
join(std::vector<std::string> const & v)
{
  std::string res;
  for (auto const & s : v)
    res += (res.empty() ? "" : ", ") + s;
  return res;
}

//! Print the options of a model with their valid values (files of `physics/<model>/`) and its
//! output variables.
void
list_options(std::ostream & os, std::string const & model, int dim)
{
  os << "simulation.model = " << model << "\n";
  for (auto const & [option, values] : python::physics_options(model, dim))
    os << "  " << option << ": " << values << "\n";
}

//! Print the numerical options of the solver and the options of every model (`--list`).
void
list_options(std::ostream & os)
{
  os << "Options of canoP (" << CANOP_DIM << "D), see settings/ for examples:\n"
     << "  simulation.space_order: 1, 2 (MUSCL)\n"
     << "  simulation.time_order: 1 (Euler), 2 (Runge-Kutta 2, SSP)\n"
     << "  simulation.scalar_limiter: " << names(LIMITERS) << "\n";
  os << "  simulation.model: " << join(python::models()) << " (directories of " << python::physics_directory()
     << ", CANOP_PHYSICS_DIR of the environment when set)\n";
  for (auto const & model : python::models())
    list_options(os, model, CANOP_DIM);
}

} // namespace canop

//! Parse the command line, run the simulation and return the exit status.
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
      {
        try
        {
          canop::list_options(std::cout);
        }
        catch (std::exception const & e)
        {
          std::cerr << "canoP: error: " << e.what() << "\n";
          status = EXIT_FAILURE;
        }
        canop::python::finalize();
      }
      return status;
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

    // errors in the input file are raised on every rank: report them once and stop
    try
    {
      kalypsso::ConfigMap config_map = kalypsso::broadcast_parameters(input_filename);
      canop::Settings     settings(config_map);
      canop::to_kalypsso_settings(settings, CANOP_DIM);

      canop::run_simulation<CANOP_DIM>(par_env, settings);
    }
    catch (std::exception const & e)
    {
      if (par_env.rank() == 0)
        std::cerr << "canoP: error: " << e.what() << "\n";
      status = EXIT_FAILURE;
    }
    // stop the Python interpreter before Kokkos is finalized (destructor of par_env)
    canop::python::finalize();
  }
  return status;
}
