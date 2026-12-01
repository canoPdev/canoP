#
# pykokkos: the physics of canoP is written in Python with pykokkos, whose kernels run with the Kokkos
# runtime of canoP. There is one Kokkos for canoP, kalypsso-core, pykokkos-base and the kernels
# compiled by pykokkos during the runs: a shared library (each kernel is a separate Python module).
# canoP builds them in its build directory:
#
# * Kokkos (external/kalypsso-core/external/kokkos), shared, built and installed at the configuration
#   in <build>/_deps/kokkos/install (a few minutes, once): kalypsso-core and canoP find it there, and
#   pykokkos compiles the kernels with it during the runs. Backend: KALYPSSO_CORE_KOKKOS_BACKEND
#   (OpenMP, or Cuda or HIP with OpenMP on the host), architecture: the Kokkos_ARCH_<arch>=ON given
#   to cmake, other Kokkos options: CANOP_KOKKOS_CMAKE_ARGS. HIP: the C++ compiler is hipcc (or
#   another compiler of HIP code), e.g. -DCMAKE_CXX_COMPILER=hipcc.
# * pykokkos-base (external/pykokkos/base, the Python bindings of Kokkos) with this Kokkos and the
#   pybind11 of canoP, during the build (target pykokkos_base), used from its build directory
#   <build>/_deps/pykokkos-base.
# * pykokkos (external/pykokkos, pure Python), used from the sources.
#
# The Python: a python3 of the environment, or the venv that canoP makes from it (below).
#
set(CANOP_KOKKOS_CMAKE_ARGS
    ""
    CACHE STRING "Other options of the Kokkos built by canoP, a list")

# The Python embedded by canoP: the python3 given to cmake (Python3_EXECUTABLE) or the first of the
# PATH (e.g. that of a module), at least 3.11. When it lacks numpy or pybind11 3.1.0, canoP uses a venv
# made from it the first time, with numpy, h5py and pybind11 3.1.0 (pip: needs access to PyPI), unless
# CANOP_PYTHON_VENV is OFF: CANOP_VENV_DIR, by default <sources>/.local/python<version> (one per version
# of Python, shared by the build directories).
option(CANOP_PYTHON_VENV "Use (and make) a venv with numpy, h5py and pybind11 3.1.0 when the Python lacks them" ON)
set(CANOP_VENV_DIR
    ""
    CACHE PATH "venv of canoP when the Python lacks numpy or pybind11 3.1.0 (empty: <sources>/.local/python<version>)")
set(CANOP_PYTHON_PACKAGES numpy h5py pybind11==3.1.0)
if(Python3_EXECUTABLE)
  set(_canop_python ${Python3_EXECUTABLE})
else()
  find_program(_canop_python NAMES python3 python REQUIRED NO_CACHE)
endif()
execute_process(
  COMMAND ${_canop_python} -c "import sys; print('%d.%d' % sys.version_info[:2])"
  OUTPUT_VARIABLE _canop_python_version
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _canop_result)
if(NOT _canop_result EQUAL 0 OR _canop_python_version VERSION_LESS 3.11)
  message(FATAL_ERROR "[canoP / pykokkos] canoP needs Python 3.11 or later: ${_canop_python} is "
                      "${_canop_python_version}. Put a newer python3 first in the PATH (e.g. a module), or give "
                      "-DPython3_EXECUTABLE=<python>")
endif()
# numpy and pybind11 3.1.0 in this Python, or in its venv (made from a Python of the same version)
string(REPLACE "." ", " _canop_python_version_tuple "${_canop_python_version}")
set(_canop_python_check
    "import sys, numpy, pybind11; sys.exit(sys.version_info[:2] != (${_canop_python_version_tuple}) or tuple(pybind11.version_info[:3]) != (3, 1, 0))")
set(_canop_venv_check "${_canop_python_check}")
execute_process(
  COMMAND ${_canop_python} -c "${_canop_python_check}"
  RESULT_VARIABLE _canop_python_ok
  OUTPUT_QUIET ERROR_QUIET)
if(CANOP_VENV_DIR)
  set(_canop_venv_dir ${CANOP_VENV_DIR})
else()
  set(_canop_venv_dir ${PROJECT_SOURCE_DIR}/.local/python${_canop_python_version})
endif()
if(NOT _canop_python_ok EQUAL 0 AND CANOP_PYTHON_VENV)
  set(_canop_venv_python ${_canop_venv_dir}/bin/python3)
  get_filename_component(_canop_venv_parent ${_canop_venv_dir} DIRECTORY)
  file(MAKE_DIRECTORY ${_canop_venv_parent})
  # one configuration at a time makes the venv (the build directories share it)
  file(LOCK ${_canop_venv_dir}.lock TIMEOUT 1800)
  set(_canop_python_ok 1)
  if(EXISTS ${_canop_venv_python})
    execute_process(
      COMMAND ${_canop_venv_python} -c "${_canop_venv_check}"
      RESULT_VARIABLE _canop_python_ok
      OUTPUT_QUIET ERROR_QUIET)
  endif()
  if(NOT _canop_python_ok EQUAL 0)
    message(STATUS "[canoP / pykokkos] ${_canop_python} (Python ${_canop_python_version}) lacks numpy or pybind11 "
                   "3.1.0: venv ${_canop_venv_dir} with ${CANOP_PYTHON_PACKAGES} (pip, once)")
    file(REMOVE_RECURSE ${_canop_venv_dir})
    execute_process(
      COMMAND ${_canop_python} -m venv ${_canop_venv_dir}
      OUTPUT_FILE ${_canop_venv_dir}.log
      ERROR_FILE ${_canop_venv_dir}.log
      RESULT_VARIABLE _canop_result)
    if(_canop_result EQUAL 0)
      execute_process(
        COMMAND ${_canop_venv_python} -m pip install --disable-pip-version-check ${CANOP_PYTHON_PACKAGES}
        OUTPUT_FILE ${_canop_venv_dir}.log
        ERROR_FILE ${_canop_venv_dir}.log
        RESULT_VARIABLE _canop_result)
    endif()
    if(NOT _canop_result EQUAL 0)
      file(REMOVE_RECURSE ${_canop_venv_dir})
      file(LOCK ${_canop_venv_dir}.lock RELEASE)
      message(
        FATAL_ERROR
          "[canoP / pykokkos] cannot make the venv ${_canop_venv_dir} from ${_canop_python} (Python >= 3.11 with "
          "venv, and pip needs access to PyPI): ${_canop_venv_dir}.log. Configure once where PyPI can be reached, "
          "or give a Python with numpy and pybind11 3.1.0 (first python3 of the PATH, or -DPython3_EXECUTABLE)")
    endif()
  endif()
  file(LOCK ${_canop_venv_dir}.lock RELEASE)
  set(_canop_python ${_canop_venv_python})
endif()
set(Python3_EXECUTABLE
    ${_canop_python}
    CACHE FILEPATH "the Python embedded by canoP" FORCE)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter Development.Embed)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE CANOP_PYBIND11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 3.1.0 EXACT CONFIG REQUIRED HINTS ${CANOP_PYBIND11_DIR})

# never the static Kokkos that kalypsso-core can build
if(KALYPSSO_CORE_KOKKOS_BUILD)
  message(STATUS "[canoP / pykokkos] KALYPSSO_CORE_KOKKOS_BUILD set to OFF: canoP builds its shared Kokkos")
endif()
set(KALYPSSO_CORE_KOKKOS_BUILD
    OFF
    CACHE BOOL "Kokkos built by kalypsso-core: never with canoP, which builds its shared Kokkos" FORCE)
if(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "Cuda")
  set(_canop_kokkos_args -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_CONSTEXPR=ON)
elseif(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "HIP")
  # the kernels of pykokkos are separate shared libraries: no relocatable device code (the default)
  set(_canop_kokkos_args -DKokkos_ENABLE_HIP=ON)
elseif(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "OpenMP")
  set(_canop_kokkos_args)
else()
  message(FATAL_ERROR "[canoP / pykokkos] KALYPSSO_CORE_KOKKOS_BACKEND must be OpenMP, Cuda or HIP "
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
# macOS: the clang of Apple has no OpenMP library. That of Homebrew (brew install libomp) is keg-only:
# FindOpenMP finds it with OpenMP_ROOT, given to Kokkos, canoP, pykokkos-base and the kernels compiled
# during the runs (CANOP_OPENMP_ROOT, set in their environment by canoP)
set(CANOP_OPENMP_ROOT "")
if(APPLE)
  if(OpenMP_ROOT)
    set(CANOP_OPENMP_ROOT ${OpenMP_ROOT})
  elseif(DEFINED ENV{OpenMP_ROOT})
    set(CANOP_OPENMP_ROOT $ENV{OpenMP_ROOT})
  else()
    set(_canop_libomp)
    find_program(_canop_brew brew NO_CACHE)
    if(_canop_brew)
      execute_process(
        COMMAND ${_canop_brew} --prefix libomp
        OUTPUT_VARIABLE _canop_libomp
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    foreach(_dir ${_canop_libomp} /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS ${_dir}/include/omp.h)
        set(CANOP_OPENMP_ROOT ${_dir})
        break()
      endif()
    endforeach()
  endif()
  if(CANOP_OPENMP_ROOT)
    set(OpenMP_ROOT ${CANOP_OPENMP_ROOT})
    set(ENV{OpenMP_ROOT} ${CANOP_OPENMP_ROOT})
    list(APPEND _canop_kokkos_args -DOpenMP_ROOT=${CANOP_OPENMP_ROOT})
    message(STATUS "[canoP / pykokkos] OpenMP: ${CANOP_OPENMP_ROOT} (OpenMP_ROOT)")
  else()
    message(STATUS "[canoP / pykokkos] macOS: no libomp found for OpenMP (brew install libomp, or "
                   "-DOpenMP_ROOT=<libomp>)")
  endif()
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
    CACHE PATH "the Kokkos built by canoP" FORCE)
set(Kokkos_ROOT ${CANOP_KOKKOS_INSTALL_DIR})

#
# pykokkos-base, built with canoP (its own CMake project: it sets BUILD_SHARED_LIBS and other global
# options), used from its build directory
#
include(ExternalProject)
set(CANOP_PYKOKKOS_BASE_DIR ${CMAKE_BINARY_DIR}/_deps/pykokkos-base)
set(_canop_pykokkos_base_openmp)
if(CANOP_OPENMP_ROOT)
  set(_canop_pykokkos_base_openmp -DOpenMP_ROOT=${CANOP_OPENMP_ROOT})
endif()
# with Cuda, each of the 24 files of view bindings of pykokkos-base takes 4.6 to 5.6 GB with nvcc
# (about 3 min), with HIP also several GB: its build has its own number of jobs, so that the jobs of a
# large build (a compute node) do not run out of memory; empty: the jobs of the build of canoP (shared)
set(CANOP_PYKOKKOS_BASE_JOBS
    ""
    CACHE STRING "Parallel jobs of the build of pykokkos-base (empty: 8 on a GPU, those of canoP otherwise)")
set(_canop_pykokkos_base_jobs ${CANOP_PYKOKKOS_BASE_JOBS})
if(NOT _canop_pykokkos_base_jobs AND KALYPSSO_CORE_KOKKOS_BACKEND MATCHES "^(Cuda|HIP)$")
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
             ${_canop_pykokkos_base_openmp}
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
