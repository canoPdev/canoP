# the library of canoP: settings, Python interpreter and physics, kernels of the solver; the
# simulation (Simulation.h, template of the dimension) is compiled with each executable. The models
# are those of physics/, known at run time.
set(CANOP_SRCS
    python/Physics.h
    python/PythonInterpreter.cpp
    python/PythonInterpreter.h
    scheme/KernelUtils.h
    scheme/RungeKutta.h
    scheme/SchemeOptions.h
    scheme/Slopes.h
    scheme/Update.h
    settings/LegacySettings.h
    settings/Settings.cpp
    settings/Settings.h
    Simulation.h
    Simulation_impl.h)

# Kokkos installed outside (KALYPSSO_CORE_KOKKOS_BUILD=OFF): its imported targets are only visible in
# the directory of kalypsso-core
if(NOT TARGET Kokkos::kokkos)
  find_package(Kokkos CONFIG REQUIRED)
endif()

# the physics of the models is written in Python with pykokkos (physics/): canoP embeds
# the interpreter, and pykokkos runs its kernels with the Kokkos runtime of canoP (one shared Kokkos
# library)
get_target_property(CANOP_KOKKOS_CORE_TYPE Kokkos::kokkoscore TYPE)
if(NOT CANOP_KOKKOS_CORE_TYPE STREQUAL "SHARED_LIBRARY")
  message(FATAL_ERROR "canoP needs the shared Kokkos library of pykokkos-base: -DCANOP_PYKOKKOS_BUILD=ON, or "
                      "-DKALYPSSO_CORE_KOKKOS_BUILD=OFF -DKokkos_ROOT=<install of Kokkos> (see Readme.md)")
endif()
# the interpreter of the environment (Python and pybind11: cmake/pykokkos.cmake), found by its
# executable: a conda environment or a venv
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.executable)"
  OUTPUT_VARIABLE CANOP_PYTHON_EXECUTABLE
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT CANOP_PYKOKKOS_BUILD)
  # found, not imported: importing pykokkos initializes Kokkos, which needs a GPU with Cuda (none on
  # a login node)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
            "import importlib.util, sys; sys.exit(importlib.util.find_spec('pykokkos') is None)"
    RESULT_VARIABLE CANOP_PYKOKKOS_STATUS
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT CANOP_PYKOKKOS_STATUS EQUAL 0)
    message(FATAL_ERROR "canoP: ${Python3_EXECUTABLE} cannot import pykokkos (see Readme.md)")
  endif()
  set(CANOP_PYTHON_PATH "")
endif()
message(STATUS "canoP: physics with pykokkos (python ${CANOP_PYTHON_EXECUTABLE}, kernels in ${CMAKE_BINARY_DIR}/pykokkos_cache)")

add_library(canop ${CANOP_SRCS})
target_include_directories(canop PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(canop PRIVATE kalypsso_warnings)
target_link_libraries(canop PUBLIC Kokkos::kokkos kalypsso::log kalypsso::core kalypsso::mpiUtils
                                   kalypsso::p4est_wrap)
target_link_libraries(canop PUBLIC pybind11::embed)
target_compile_definitions(
  canop
  PRIVATE CANOP_PYTHON_EXECUTABLE="${CANOP_PYTHON_EXECUTABLE}" CANOP_PYTHON_PATH="${CANOP_PYTHON_PATH}"
          CANOP_PHYSICS_DIR="${CMAKE_SOURCE_DIR}/physics"
          CANOP_KOKKOS_LIB_DIR="$<TARGET_FILE_DIR:Kokkos::kokkoscore>"
          CANOP_PYKOKKOS_CACHE_DIR="${CMAKE_BINARY_DIR}/pykokkos_cache")
add_library(canop::canop ALIAS canop)
if(CANOP_BLOCK_TEAM_POLICY)
  target_compile_definitions(canop PUBLIC CANOP_BLOCK_TEAM_POLICY)
endif()

# one executable per dimension, as canoP-legacy (canoP_2d, canoP_3d)
foreach(DIM 2 3)
  set(EXE_NAME "canoP_${DIM}d")
  add_executable(${EXE_NAME} canoP.cpp)
  target_compile_definitions(${EXE_NAME} PRIVATE CANOP_DIM=${DIM})
  target_link_libraries(${EXE_NAME} PRIVATE kalypsso_warnings)
  target_link_libraries(
    ${EXE_NAME}
    PRIVATE canop::canop
            kalypsso::core
            kalypsso::log
            kalypsso::p4est_wrap
            kalypsso::config
            Kokkos::kokkos
            kalypsso::monitoring)
  if(KALYPSSO_CORE_USE_CPPTRACE)
    target_link_libraries(${EXE_NAME} PRIVATE cpptrace::cpptrace)
  endif()
  # pykokkos-base (CANOP_PYKOKKOS_BUILD) is built with each executable, alongside kalypsso-core and
  # the library canop
  if(TARGET pykokkos_base)
    add_dependencies(${EXE_NAME} pykokkos_base)
  endif()
endforeach()
