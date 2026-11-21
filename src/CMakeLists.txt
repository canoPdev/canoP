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

add_library(canop ${CANOP_SRCS})
target_include_directories(canop PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/src)
target_link_libraries(canop PRIVATE kalypsso_warnings)
target_link_libraries(canop PUBLIC Kokkos::kokkos kalypsso::log kalypsso::core kalypsso::mpiUtils
                                   kalypsso::p4est_wrap)
add_library(canop::canop ALIAS canop)
if(CANOP_BLOCK_TEAM_POLICY)
  target_compile_definitions(canop PUBLIC CANOP_BLOCK_TEAM_POLICY)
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
