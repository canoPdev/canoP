# Tests of canoP (ctest):
#
# * unit tests of the limiters and the settings (label "unit"), see unit/, and the check of the
#   translations of canoP studio (label "unit"), tools/trame/check_i18n.py;
# * regression tests: short runs compared with stored reference outputs (label "regression", and
#   "3d" for the 3D cases), see regression/regression.py and regression/cases.py;
# * physical properties without reference outputs (label "physics"), see physics/physics.py.
#
# The Python tests are skipped (exit code 77) when numpy or h5py is missing.

add_subdirectory(unit)

find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
  message(WARNING "canoP regression tests disabled: python3 not found")
  return()
endif()

# translations of canoP studio: every text of the studio has its English translation
add_test(NAME studio_i18n COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/trame/check_i18n.py)
set_tests_properties(studio_i18n PROPERTIES LABELS unit)

# physical properties without reference outputs (label "physics"), with canoP_2d
foreach(CHECK outflow mirror energy porous drag)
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
endforeach()
