// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file PythonInterpreter.cpp
 * \brief Embedded Python interpreter and the module `canop_cpp` imported by the Python physics.
 */
#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <python/PythonInterpreter.h>

namespace py = pybind11;

namespace
{

std::unique_ptr<py::scoped_interpreter> g_interpreter;
canop::Settings const *                 g_settings = nullptr;

//! Settings of the run, read by `canop_cpp`.
canop::Settings const &
settings()
{
  if (g_settings == nullptr)
    throw std::runtime_error("canop_cpp: no settings (the physics of a run reads its parameters)");
  return *g_settings;
}

//! Memory space of the arrays of canoP: that of the default execution space of Kokkos.
using ArrayMemory = Kokkos::DefaultExecutionSpace::memory_space;

//! Name of that memory space for pykokkos (pk.HostSpace, pk.CudaSpace, ...).
std::string
memory_space_name()
{
  if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, ArrayMemory>::accessible)
    return "HostSpace";
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<ArrayMemory, Kokkos::CudaSpace>)
    return "CudaSpace";
#endif
#ifdef KOKKOS_ENABLE_HIP
  if constexpr (std::is_same_v<ArrayMemory, Kokkos::HIPSpace>)
    return "HIPSpace";
#endif
  return ArrayMemory::name();
}

/**
 * \brief Copy of a numpy array in the memory space of the arrays of canoP.
 *
 * The result is a numpy array of the same shape and type that owns that memory. On a GPU its data
 * is device memory: the array is only given to pykokkos (as a view of that memory space), never
 * read in Python.
 */
py::array
device_copy(py::array const & a)
{
  py::array c = py::array::ensure(a, py::array::c_style);
  if (!c)
    throw std::invalid_argument("canop_cpp.device_copy: not an array");
  const auto n = static_cast<size_t>(c.nbytes());
  using Buffer = Kokkos::View<unsigned char *, ArrayMemory>;
  auto * buffer = new Buffer(Kokkos::view_alloc(Kokkos::WithoutInitializing, "canop_cpp::device_copy"), std::max<size_t>(n, 1));
  const Kokkos::View<const unsigned char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> host(
    static_cast<const unsigned char *>(c.data()), n);
  Kokkos::deep_copy(Kokkos::subview(*buffer, std::make_pair(size_t(0), n)), host);
  py::capsule                   owner(buffer, [](void * p) { delete static_cast<Buffer *>(p); });
  const std::vector<py::ssize_t> shape(c.shape(), c.shape() + c.ndim());
  return py::array(c.dtype(), shape, buffer->data(), owner);
}

} // namespace

/**
 * \brief Module `canop_cpp`, imported by the Python physics.
 *
 * `get_real`, `get_int`, `get_string`, `get_bool` read the parameters of the run (recorded in
 * Settings like those read by the C++ code); `memory_space` and `device_copy` give the memory
 * space of the arrays of canoP.
 */
PYBIND11_EMBEDDED_MODULE(canop_cpp, m)
{
  m.doc() = "parameters of the run of canoP (input file), memory of its arrays";
  m.def("get_real", [](std::string const & s, std::string const & k, double d) { return settings().getReal(s, k, d); });
  m.def("get_int", [](std::string const & s, std::string const & k, int d) { return settings().getInteger(s, k, d); });
  m.def("get_string",
        [](std::string const & s, std::string const & k, std::string const & d) { return settings().getString(s, k, d); });
  m.def("get_bool", [](std::string const & s, std::string const & k, bool d) { return settings().getBool(s, k, d); });
  m.def("memory_space", &memory_space_name, "memory space of the arrays given to the physics (HostSpace, CudaSpace, HIPSpace)");
  m.def("device_copy", &device_copy, "copy of a numpy array in the memory of the arrays of canoP");
}

namespace canop::python
{

std::string
physics_directory()
{
  // a relative path is relative to the working directory of the run (canoP studio sets
  // canoP_physics, the copy of the physics of the run)
  char const * const dir = std::getenv("CANOP_PHYSICS_DIR");
  if (dir == nullptr || *dir == '\0')
    return CANOP_PHYSICS_DIR;
  return std::filesystem::absolute(dir).lexically_normal().string();
}

//! Start the interpreter and load the package `physics` (once per process).
static void
start()
{
  if (g_interpreter)
    return;

  // pykokkos compiles the kernels with cmake in child processes, which inherit the signal mask of
  // this thread. cmake (libuv) detects the end of its own children through SIGCHLD only: when
  // SIGCHLD is blocked (as in some Slurm jobs), it waits forever, idle, at its first command
  sigset_t chld, previous;
  sigemptyset(&chld);
  sigaddset(&chld, SIGCHLD);
  if (pthread_sigmask(SIG_UNBLOCK, &chld, &previous) == 0 && sigismember(&previous, SIGCHLD) == 1)
    setenv("CANOP_SIGCHLD_UNBLOCKED", "1", 1); // reported by physics/jit.py when it runs CMake

  PyConfig config;
  PyConfig_InitPythonConfig(&config);
  // the Python of the build, found from its executable as when it runs (the prefix of a conda
  // environment, or the base Python and the site-packages of a venv), unless PYTHONHOME is set
  if (std::getenv("PYTHONHOME") == nullptr)
    PyConfig_SetBytesString(&config, &config.program_name, CANOP_PYTHON_EXECUTABLE);
  config.install_signal_handlers = 0; // keep the signal handlers of canoP and MPI
  g_interpreter = std::make_unique<py::scoped_interpreter>(&config, 0, nullptr, false);

  // pykokkos and pykokkos-base built with canoP (cmake/pykokkos.cmake), first in sys.path
  {
    auto              path = py::module_::import("sys").attr("path");
    std::string const dirs = CANOP_PYTHON_PATH;
    int               index = 0;
    for (std::size_t begin = 0; begin < dirs.size();)
    {
      std::size_t end = dirs.find(':', begin);
      if (end == std::string::npos)
        end = dirs.size();
      if (end > begin)
        path.attr("insert")(index++, dirs.substr(begin, end - begin));
      begin = end + 1;
    }
  }

  // the Kokkos of canoP for the kernels compiled by pykokkos, and the cache directory of the
  // compiled kernels (shared by the runs)
  auto environ = py::module_::import("os").attr("environ");
  environ.attr("setdefault")("PK_KOKKOS_LIB_PATH", CANOP_KOKKOS_LIB_DIR);
  environ.attr("setdefault")("CANOP_PYKOKKOS_CACHE", CANOP_PYKOKKOS_CACHE_DIR);
  // macOS: the OpenMP of Homebrew for the CMake of the kernels (cmake/pykokkos.cmake)
  if (std::string(CANOP_OPENMP_ROOT).size() > 0)
    environ.attr("setdefault")("OpenMP_ROOT", CANOP_OPENMP_ROOT);

  // the package physics (the models), loaded from physics_directory() without adding the sources
  // of canoP to sys.path
  const std::string directory = physics_directory();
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
