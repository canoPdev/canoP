set(CANOP_SRCS
    init/BoundaryConditions.h
    init/InitialConditions.h
    init/Bifluid5eqProblems.h
    init/Bifluid7eqProblems.h
    init/MonofluidProblems.h
    init/Problems.h
    init/ProblemsCommon.h
    io/Fields.h
    settings/LegacySettings.h
    settings/Settings.cpp
    settings/Settings.h
    models/Bifluid5eq.h
    models/Bifluid7eq.h
    models/common.h
    models/Eos.h
    models/Monofluid.h
    models/Variables.h
    physics/CppPhysics.h
    physics/Physics.h
    scheme/ConsToPrim.h
    scheme/Fluxes.h
    scheme/KernelUtils.h
    scheme/RefineFlags.h
    scheme/RungeKutta.h
    scheme/Slopes.h
    scheme/Sources.h
    scheme/TimeStep.h
    scheme/Update.h
    scheme/WallFluxes.h
    SolverFiniteVolume.h
    SolverFiniteVolume_impl.h)

# one source file per explicit instantiation of the solver (model x dimension), compiled in
# parallel
foreach(CANOP_MODEL Monofluid Bifluid5eq Bifluid7eq)
  foreach(CANOP_DIM 2 3)
    set(INST_SRC ${CMAKE_CURRENT_BINARY_DIR}/instances/SolverFiniteVolume_${CANOP_MODEL}_${CANOP_DIM}d.cpp)
    configure_file(SolverFiniteVolume_inst.cpp.in ${INST_SRC} @ONLY)
    list(APPEND CANOP_SRCS ${INST_SRC})
  endforeach()
endforeach()

# Kokkos installed outside (KALYPSSO_CORE_KOKKOS_BUILD=OFF): its imported targets are only visible in
# the directory of kalypsso-core
if(NOT TARGET Kokkos::kokkos)
  find_package(Kokkos CONFIG REQUIRED)
endif()

add_library(canop ${CANOP_SRCS})
target_include_directories(canop PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/src)
target_link_libraries(canop PRIVATE kalypsso_warnings)
target_link_libraries(canop PUBLIC Kokkos::kokkos kalypsso::log kalypsso::core kalypsso::mpiUtils
                                   kalypsso::p4est_wrap)
add_library(canop::canop ALIAS canop)
if(CANOP_BLOCK_TEAM_POLICY)
  target_compile_definitions(canop PUBLIC CANOP_BLOCK_TEAM_POLICY)
endif()

# physics written in Python with pykokkos (src/physics/PykokkosPhysics.h, python/canop/pykokkos)
if(CANOP_ENABLE_PYKOKKOS)
  # pykokkos runs its kernels with the Kokkos runtime of canoP: one shared Kokkos library
  get_target_property(CANOP_KOKKOS_CORE_TYPE Kokkos::kokkoscore TYPE)
  if(NOT CANOP_KOKKOS_CORE_TYPE STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR "CANOP_ENABLE_PYKOKKOS needs the shared Kokkos library of pykokkos-base: "
                        "-DKALYPSSO_CORE_KOKKOS_BUILD=OFF -DKokkos_ROOT=<install of Kokkos>")
  endif()
  find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter Development.Embed)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE CANOP_PYBIND11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 3.1.0 EXACT CONFIG REQUIRED HINTS ${CANOP_PYBIND11_DIR})
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.prefix)"
    OUTPUT_VARIABLE CANOP_PYTHON_HOME
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pykokkos"
    RESULT_VARIABLE CANOP_PYKOKKOS_STATUS
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT CANOP_PYKOKKOS_STATUS EQUAL 0)
    message(FATAL_ERROR "CANOP_ENABLE_PYKOKKOS: ${Python3_EXECUTABLE} cannot import pykokkos")
  endif()
  target_sources(canop PRIVATE physics/PythonInterpreter.cpp physics/PythonInterpreter.h physics/PykokkosPhysics.h)
  target_link_libraries(canop PUBLIC pybind11::embed)
  target_compile_definitions(canop PUBLIC CANOP_ENABLE_PYKOKKOS)
  target_compile_definitions(
    canop
    PRIVATE CANOP_PYTHON_HOME="${CANOP_PYTHON_HOME}" CANOP_PYTHON_DIR="${CMAKE_SOURCE_DIR}/python"
            CANOP_KOKKOS_LIB_DIR="$<TARGET_FILE_DIR:Kokkos::kokkoscore>"
            CANOP_PYKOKKOS_CACHE_DIR="${CMAKE_BINARY_DIR}/pykokkos_cache")
  message(STATUS "canoP: physics with pykokkos (python ${Python3_EXECUTABLE}, kernels in ${CMAKE_BINARY_DIR}/pykokkos_cache)")
endif()

# one executable per dimension, as canoP-legacy (canoP_2d, canoP_3d)
foreach(DIM 2 3)
  set(EXE_NAME "canoP_${DIM}d")
  add_executable(${EXE_NAME} app/canoP.cpp)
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
endforeach()
