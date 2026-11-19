// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/embed.h>

#include <physics/PythonInterpreter.h>

namespace py = pybind11;

namespace
{

std::unique_ptr<py::scoped_interpreter> g_interpreter;
canop::Settings const *                 g_settings = nullptr;

canop::Settings const &
settings()
{
  if (g_settings == nullptr)
    throw std::runtime_error("canop_cpp: no settings (canoP did not start the Python physics)");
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

void
initialize(Settings const & s)
{
  g_settings = &s;
  if (g_interpreter)
    return;

  PyConfig config;
  PyConfig_InitPythonConfig(&config);
  // the Python of the build (its standard library and pykokkos), unless PYTHONHOME is set
  if (std::getenv("PYTHONHOME") == nullptr)
    PyConfig_SetBytesString(&config, &config.home, CANOP_PYTHON_HOME);
  config.install_signal_handlers = 0; // keep the signal handlers of canoP and MPI
  g_interpreter = std::make_unique<py::scoped_interpreter>(&config, 0, nullptr, false);

  // the Python sources of canoP (python/canop), the Kokkos of canoP for the kernels compiled by
  // pykokkos, and the directory of the compiled kernels (shared by the runs)
  py::module_::import("sys").attr("path").attr("insert")(0, CANOP_PYTHON_DIR);
  auto environ = py::module_::import("os").attr("environ");
  environ.attr("setdefault")("PK_KOKKOS_LIB_PATH", CANOP_KOKKOS_LIB_DIR);
  environ.attr("setdefault")("CANOP_PYKOKKOS_CACHE", CANOP_PYKOKKOS_CACHE_DIR);
}

void
finalize()
{
  if (not g_interpreter)
    return;
  // release the views of pykokkos while Kokkos is alive (canoP finalizes Kokkos, not pykokkos)
  py::module_::import("canop.pykokkos").attr("shutdown")();
  g_interpreter.reset();
  g_settings = nullptr;
}

} // namespace canop::python
