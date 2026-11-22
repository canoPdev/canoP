#
# pykokkos: the physics of canoP is written in Python with pykokkos, whose kernels run with the Kokkos
# runtime of canoP. There is one Kokkos for canoP, kalypsso-core, pykokkos-base and the kernels
# compiled by pykokkos during the runs: a shared library (each kernel is a separate Python module).
#
# CANOP_PYKOKKOS_BUILD=ON (default): canoP builds them in its build directory:
#
# * Kokkos (external/kalypsso-core/external/kokkos), shared, built and installed at the configuration
#   in <build>/_deps/kokkos/install (a few minutes, once): kalypsso-core and canoP find it there, and
#   pykokkos compiles the kernels with it during the runs. Backend: KALYPSSO_CORE_KOKKOS_BACKEND
#   (OpenMP, or Cuda with OpenMP on the host), architecture: the Kokkos_ARCH_<arch>=ON given to
#   cmake, other Kokkos options: CANOP_KOKKOS_CMAKE_ARGS.
# * pykokkos-base (external/pykokkos/base, the Python bindings of Kokkos) with this Kokkos and the
#   pybind11 of canoP, during the build (target pykokkos_base), used from its build directory
#   <build>/_deps/pykokkos-base.
# * pykokkos (external/pykokkos, pure Python), used from the sources.
#
# The Python environment gives the interpreter, numpy and pybind11 3.1.0 (and h5py for the tools).
#
# CANOP_PYKOKKOS_BUILD=OFF: Kokkos and pykokkos are installed outside (Readme.md): -DKokkos_ROOT=<the
# shared Kokkos of pykokkos-base>, and pykokkos importable by the python given to cmake.
#
option(CANOP_PYKOKKOS_BUILD "Build the shared Kokkos, pykokkos-base and pykokkos in the build directory" ON)
set(CANOP_KOKKOS_CMAKE_ARGS
    ""
    CACHE STRING "Other options of the Kokkos built by canoP (CANOP_PYKOKKOS_BUILD=ON), a list")

# the Python of pykokkos, embedded by canoP, and its pybind11
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter Development.Embed)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE CANOP_PYBIND11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 3.1.0 EXACT CONFIG REQUIRED HINTS ${CANOP_PYBIND11_DIR})

if(NOT CANOP_PYKOKKOS_BUILD)
  return()
endif()

if(KALYPSSO_CORE_KOKKOS_BUILD)
  message(FATAL_ERROR "[canoP / pykokkos] CANOP_PYKOKKOS_BUILD builds the shared Kokkos of canoP: "
                      "KALYPSSO_CORE_KOKKOS_BUILD must be OFF")
endif()
if(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "Cuda")
  set(_canop_kokkos_args -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_CONSTEXPR=ON)
elseif(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "OpenMP")
  set(_canop_kokkos_args)
else()
  message(FATAL_ERROR "[canoP / pykokkos] KALYPSSO_CORE_KOKKOS_BACKEND must be OpenMP or Cuda "
                      "(is '${KALYPSSO_CORE_KOKKOS_BACKEND}')")
endif()

#
# Kokkos, built and installed now: kalypsso-core and canoP need it to be configured
#
set(CANOP_KOKKOS_SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/kalypsso-core/external/kokkos)
set(CANOP_KOKKOS_DIR ${CMAKE_BINARY_DIR}/_deps/kokkos)
set(CANOP_KOKKOS_INSTALL_DIR ${CANOP_KOKKOS_DIR}/install)
if(NOT EXISTS ${CANOP_KOKKOS_SOURCE_DIR}/CMakeLists.txt)
  message(FATAL_ERROR "[canoP / pykokkos] no Kokkos in ${CANOP_KOKKOS_SOURCE_DIR}: "
                      "git submodule update --init --recursive")
endif()
# the architectures given to cmake (-DKokkos_ARCH_AMPERE80=ON, ...)
get_cmake_property(_canop_cache_variables CACHE_VARIABLES)
foreach(_var IN LISTS _canop_cache_variables)
  if(_var MATCHES "^Kokkos_ARCH_[A-Z0-9_]+$" AND ${_var})
    list(APPEND _canop_kokkos_args -D${_var}=ON)
  endif()
endforeach()
list(
  APPEND
  _canop_kokkos_args
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
  -DCMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD}
  -DCMAKE_CXX_EXTENSIONS=OFF
  -DCMAKE_INSTALL_PREFIX=${CANOP_KOKKOS_INSTALL_DIR}
  -DBUILD_SHARED_LIBS=ON
  -DKokkos_ENABLE_SERIAL=ON
  -DKokkos_ENABLE_OPENMP=ON
  ${CANOP_KOKKOS_CMAKE_ARGS})
list(SORT _canop_kokkos_args)
string(REPLACE ";" "\n" _canop_kokkos_stamp "${_canop_kokkos_args}\n")

set(_canop_kokkos_installed FALSE)
if(EXISTS ${CANOP_KOKKOS_DIR}/canop-options.txt)
  file(READ ${CANOP_KOKKOS_DIR}/canop-options.txt _canop_previous)
  file(GLOB _canop_kokkos_config ${CANOP_KOKKOS_INSTALL_DIR}/lib*/cmake/Kokkos/KokkosConfig.cmake)
  if(_canop_previous STREQUAL _canop_kokkos_stamp AND _canop_kokkos_config)
    set(_canop_kokkos_installed TRUE)
  endif()
endif()

if(NOT _canop_kokkos_installed)
  if(DEFINED ENV{CMAKE_BUILD_PARALLEL_LEVEL})
    set(_canop_jobs $ENV{CMAKE_BUILD_PARALLEL_LEVEL})
  else()
    cmake_host_system_information(RESULT _canop_jobs QUERY NUMBER_OF_PHYSICAL_CORES)
    if(_canop_jobs GREATER 16)
      set(_canop_jobs 16)
    endif()
  endif()
  message(STATUS "[canoP / pykokkos] building Kokkos (shared, ${KALYPSSO_CORE_KOKKOS_BACKEND}) in "
                 "${CANOP_KOKKOS_DIR} with ${_canop_jobs} jobs: a few minutes, once")
  file(REMOVE_RECURSE ${CANOP_KOKKOS_DIR})
  file(MAKE_DIRECTORY ${CANOP_KOKKOS_DIR})
  string(TIMESTAMP _canop_t0 "%s")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S ${CANOP_KOKKOS_SOURCE_DIR} -B ${CANOP_KOKKOS_DIR}/build ${_canop_kokkos_args}
    OUTPUT_FILE ${CANOP_KOKKOS_DIR}/configure.log
    ERROR_FILE ${CANOP_KOKKOS_DIR}/configure.log
    RESULT_VARIABLE _canop_result)
  if(NOT _canop_result EQUAL 0)
    message(FATAL_ERROR "[canoP / pykokkos] configuration of Kokkos failed: ${CANOP_KOKKOS_DIR}/configure.log")
  endif()
  execute_process(
    COMMAND ${CMAKE_COMMAND} --build ${CANOP_KOKKOS_DIR}/build --target install --parallel ${_canop_jobs}
    OUTPUT_FILE ${CANOP_KOKKOS_DIR}/build.log
    ERROR_FILE ${CANOP_KOKKOS_DIR}/build.log
    RESULT_VARIABLE _canop_result)
  if(NOT _canop_result EQUAL 0)
    message(FATAL_ERROR "[canoP / pykokkos] build of Kokkos failed: ${CANOP_KOKKOS_DIR}/build.log")
  endif()
  file(WRITE ${CANOP_KOKKOS_DIR}/canop-options.txt "${_canop_kokkos_stamp}")
  string(TIMESTAMP _canop_t1 "%s")
  math(EXPR _canop_seconds "${_canop_t1} - ${_canop_t0}")
  message(STATUS "[canoP / pykokkos] Kokkos installed in ${CANOP_KOKKOS_INSTALL_DIR} (${_canop_seconds} s)")
endif()

file(GLOB _canop_kokkos_config ${CANOP_KOKKOS_INSTALL_DIR}/lib*/cmake/Kokkos/KokkosConfig.cmake)
get_filename_component(_canop_kokkos_cmake_dir "${_canop_kokkos_config}" DIRECTORY)
set(Kokkos_DIR
    ${_canop_kokkos_cmake_dir}
    CACHE PATH "the Kokkos built by canoP (CANOP_PYKOKKOS_BUILD)" FORCE)
set(Kokkos_ROOT ${CANOP_KOKKOS_INSTALL_DIR})

#
# pykokkos-base, built with canoP (its own CMake project: it sets BUILD_SHARED_LIBS and other global
# options), used from its build directory
#
include(ExternalProject)
set(CANOP_PYKOKKOS_BASE_DIR ${CMAKE_BINARY_DIR}/_deps/pykokkos-base)
# with Cuda, each of the 24 files of view bindings of pykokkos-base takes 4.6 to 5.6 GB with nvcc
# (about 3 min): its build has its own number of jobs, so that the jobs of a large build (a compute
# node) do not run out of memory; empty: the jobs of the build of canoP (shared)
set(CANOP_PYKOKKOS_BASE_JOBS
    ""
    CACHE STRING "Parallel jobs of the build of pykokkos-base (empty: 8 with Cuda, those of canoP otherwise)")
set(_canop_pykokkos_base_jobs ${CANOP_PYKOKKOS_BASE_JOBS})
if(NOT _canop_pykokkos_base_jobs AND KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "Cuda")
  set(_canop_pykokkos_base_jobs 8)
endif()
set(_canop_pykokkos_base_build)
if(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "Cuda")
  # pykokkos-base compiles through the launcher of Kokkos (kokkos_launch_compiler), which gives the
  # nvcc_wrapper of the install NVCC_WRAPPER_DEFAULT_COMPILER = CMAKE_CXX_COMPILER when it is not set:
  # here the nvcc_wrapper of the sources, which then calls itself without end (bash shell level
  # 1000, out of memory). The host compiler of nvcc_wrapper is given explicitly (its own default).
  if(DEFINED ENV{NVCC_WRAPPER_DEFAULT_COMPILER} AND NOT "$ENV{NVCC_WRAPPER_DEFAULT_COMPILER}" MATCHES "nvcc_wrapper")
    set(_canop_host_compiler $ENV{NVCC_WRAPPER_DEFAULT_COMPILER})
  else()
    set(_canop_host_compiler g++)
  endif()
  set(_canop_pykokkos_base_build
      BUILD_COMMAND ${CMAKE_COMMAND} -E env NVCC_WRAPPER_DEFAULT_COMPILER=${_canop_host_compiler} ${CMAKE_COMMAND}
      --build <BINARY_DIR> --parallel ${_canop_pykokkos_base_jobs})
elseif(_canop_pykokkos_base_jobs)
  set(_canop_pykokkos_base_build BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --parallel
                                 ${_canop_pykokkos_base_jobs})
endif()
ExternalProject_Add(
  pykokkos_base
  SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/pykokkos/base
  PREFIX ${CMAKE_BINARY_DIR}/_deps/pykokkos-base-ep
  BINARY_DIR ${CANOP_PYKOKKOS_BASE_DIR}
  ${_canop_pykokkos_base_build}
  CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release
             -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
             -DCMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD}
             -DKokkos_DIR=${Kokkos_DIR}
             -DKokkos_ROOT=${CANOP_KOKKOS_INSTALL_DIR}
             -DENABLE_INTERNAL_KOKKOS=OFF
             -Dpybind11_DIR=${CANOP_PYBIND11_DIR}
             # the python of canoP, also for the search of pybind11 (FindPythonInterp)
             -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
             -DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}
             # the views used by canoP: LayoutRight (no LayoutLeft), no memory traits, ranks 1 to 3
             -DENABLE_LAYOUTS=OFF
             -DENABLE_MEMORY_TRAITS=OFF
             -DENABLE_VIEW_RANKS=3
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS ${CANOP_PYKOKKOS_BASE_DIR}/kokkos/__init__.py)

# the directories added to the sys.path of the Python of canoP: pykokkos and pykokkos-base
set(CANOP_PYTHON_PATH "${PROJECT_SOURCE_DIR}/external/pykokkos:${CANOP_PYKOKKOS_BASE_DIR}")
message(STATUS "[canoP / pykokkos] Kokkos ${CANOP_KOKKOS_INSTALL_DIR}, pykokkos-base ${CANOP_PYKOKKOS_BASE_DIR}, "
               "pykokkos ${PROJECT_SOURCE_DIR}/external/pykokkos")
