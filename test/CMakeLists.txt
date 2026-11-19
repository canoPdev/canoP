# Tests of canoP (ctest):
#
# * unit tests of the models, limiters and settings (label "unit"),
# * regression tests: short runs compared with stored reference outputs of canoP-legacy or canoP
#   (label "regression", and "3d" for the 3D cases), see regression/regression.py,
# * physical properties without reference outputs (label "physics"), see physics/physics.py,
# * with CANOP_ENABLE_PYKOKKOS, the regression cases with the physics written with pykokkos (label
#   "pykokkos", same references).

add_subdirectory(unit)

find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
  message(WARNING "canoP regression tests disabled: python3 not found")
  return()
endif()

# physical properties without reference outputs (label "physics")
foreach(CHECK outflow mirror energy)
  add_test(
    NAME physics_${CHECK}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/physics/physics.py ${CHECK} --exe-2d
            $<TARGET_FILE:canoP_2d> --workdir ${CMAKE_CURRENT_BINARY_DIR}/physics_runs)
  set_tests_properties(physics_${CHECK} PROPERTIES LABELS physics SKIP_RETURN_CODE 77)
endforeach()

set(REGRESSION_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/regression/regression.py)
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/regression/cases.py
  OUTPUT_VARIABLE REGRESSION_CASES
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE CASES_STATUS)
separate_arguments(REGRESSION_CASES UNIX_COMMAND "${REGRESSION_CASES}")
if(NOT CASES_STATUS EQUAL 0)
  message(WARNING "canoP regression tests disabled: cannot read regression/cases.py")
  return()
endif()

foreach(CASE_DIM ${REGRESSION_CASES})
  string(REPLACE ":" ";" CASE_DIM_LIST ${CASE_DIM})
  list(GET CASE_DIM_LIST 0 CASE)
  list(GET CASE_DIM_LIST 1 DIM)
  add_test(
    NAME regression_${CASE}
    COMMAND ${Python3_EXECUTABLE} ${REGRESSION_SCRIPT} run ${CASE} --exe-2d $<TARGET_FILE:canoP_2d>
            --exe-3d $<TARGET_FILE:canoP_3d> --workdir ${CMAKE_CURRENT_BINARY_DIR}/regression_runs)
  set(LABELS regression)
  if(DIM EQUAL 3)
    list(APPEND LABELS 3d)
  endif()
  set_tests_properties(regression_${CASE} PROPERTIES LABELS "${LABELS}" SKIP_RETURN_CODE 77)

  # the same case with the physics written with pykokkos (label "pykokkos"), compared with the same
  # reference
  if(CANOP_ENABLE_PYKOKKOS)
    add_test(
      NAME pykokkos_${CASE}
      COMMAND ${Python3_EXECUTABLE} ${REGRESSION_SCRIPT} run ${CASE} --physics pykokkos --exe-2d
              $<TARGET_FILE:canoP_2d> --exe-3d $<TARGET_FILE:canoP_3d> --workdir
              ${CMAKE_CURRENT_BINARY_DIR}/pykokkos_runs)
    set(PK_LABELS pykokkos)
    if(DIM EQUAL 3)
      list(APPEND PK_LABELS 3d)
    endif()
    set_tests_properties(pykokkos_${CASE} PROPERTIES LABELS "${PK_LABELS}" SKIP_RETURN_CODE 77)
  endif()
endforeach()
