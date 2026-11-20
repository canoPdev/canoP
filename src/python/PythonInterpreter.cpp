// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <csignal>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <python/PythonInterpreter.h>

namespace py = pybind11;

namespace
{

std::unique_ptr<py::scoped_interpreter> g_interpreter;
canop::Settings const *                 g_settings = nullptr;

canop::Settings const &
settings()
{
  if (g_settings == nullptr)
    throw std::runtime_error("canop_cpp: no settings (the physics of a run reads its parameters)");
  return *g_settings;
}

} // namespace

//! the parameters of the run, recorded as those read by the C++ code
PYBIND11_EMBEDDED_MODULE(canop_cpp, m)
{
  m.doc() = "parameters of the run of canoP (input file)";
  m.def("get_real", [](std::string const & s, std::string const & k, double d) { return settings().getReal(s, k, d); });
  m.def("get_int", [](std::string const & s, std::string const & k, int d) { return settings().getInteger(s, k, d); });
  m.def("get_string",
        [](std::string const & s, std::string const & k, std::string const & d) { return settings().getString(s, k, d); });
  m.def("get_bool", [](std::string const & s, std::string const & k, bool d) { return settings().getBool(s, k, d); });
}

namespace canop::python
{

//! start the interpreter (once per process)
static void
start()
{
  if (g_interpreter)
    return;

  // pykokkos compiles the kernels with cmake in child processes, which inherit the signal mask of
  // this thread. cmake (libuv) learns the end of its own children from SIGCHLD only: with SIGCHLD
  // blocked here, it waits forever (no CPU used) at its first command (seen in a Slurm job)
  sigset_t chld, previous;
  sigemptyset(&chld);
  sigaddset(&chld, SIGCHLD);
  if (pthread_sigmask(SIG_UNBLOCK, &chld, &previous) == 0 && sigismember(&previous, SIGCHLD) == 1)
    setenv("CANOP_SIGCHLD_UNBLOCKED", "1", 1); // reported by physics/jit.py when it runs CMake

  PyConfig config;
  PyConfig_InitPythonConfig(&config);
  // the Python of the build (its standard library and pykokkos), unless PYTHONHOME is set
  if (std::getenv("PYTHONHOME") == nullptr)
    PyConfig_SetBytesString(&config, &config.home, CANOP_PYTHON_HOME);
  config.install_signal_handlers = 0; // keep the signal handlers of canoP and MPI
  g_interpreter = std::make_unique<py::scoped_interpreter>(&config, 0, nullptr, false);

  // the Kokkos of canoP for the kernels compiled by pykokkos, and the directory of the compiled
  // kernels (shared by the runs)
  auto environ = py::module_::import("os").attr("environ");
  environ.attr("setdefault")("PK_KOKKOS_LIB_PATH", CANOP_KOKKOS_LIB_DIR);
  environ.attr("setdefault")("CANOP_PYKOKKOS_CACHE", CANOP_PYKOKKOS_CACHE_DIR);

  // the package physics (the models: physics/ of the sources of canoP), loaded from its directory
  // (without the sources of canoP in sys.path)
  const std::string directory = CANOP_PHYSICS_DIR;
  auto              util = py::module_::import("importlib.util");
  py::list          locations;
  locations.append(directory);
  auto spec = util.attr("spec_from_file_location")(
    "physics", directory + "/__init__.py", py::arg("submodule_search_locations") = locations);
  auto module = util.attr("module_from_spec")(spec);
  py::module_::import("sys").attr("modules")["physics"] = module;
  spec.attr("loader").attr("exec_module")(module);
}

void
initialize(Settings const & s)
{
  g_settings = &s;
  start();
}

std::vector<std::string>
models()
{
  start();
  try
  {
    return py::module_::import("physics").attr("model_names")().cast<std::vector<std::string>>();
  }
  catch (py::error_already_set const & e)
  {
    throw std::runtime_error(std::string("physics (physics): ") + e.what());
  }
}

std::vector<std::pair<std::string, std::string>>
physics_options(std::string const & model, int dim)
{
  start();
  std::vector<std::pair<std::string, std::string>> res;
  try
  {
    for (auto const & item : py::module_::import("physics").attr("list_options")(model, dim))
    {
      auto t = item.cast<py::tuple>();
      res.emplace_back(t[0].cast<std::string>(), t[1].cast<std::string>());
    }
  }
  catch (py::error_already_set const & e)
  {
    throw std::runtime_error(std::string("physics (physics): ") + e.what());
  }
  return res;
}

void
finalize()
{
  if (not g_interpreter)
    return;
  // release the views of pykokkos while Kokkos is alive (canoP finalizes Kokkos, not pykokkos)
  py::module_::import("physics").attr("shutdown")();
  g_interpreter.reset();
  g_settings = nullptr;
}

} // namespace canop::python
