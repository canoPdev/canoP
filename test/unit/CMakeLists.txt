# googletest, as kalypsso-core (downloaded into external/googletest)
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG release-1.12.0
  SOURCE_DIR ${CMAKE_SOURCE_DIR}/external/googletest)
set(INSTALL_GTEST
    OFF
    CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(
  canop_unit_tests
  main.cpp
  test_utils.h
  test_eos.cpp
  test_limiters.cpp
  test_models.cpp
  test_relaxations.cpp
  test_settings.cpp
  test_variables.cpp
  test_boundaries.cpp)
target_link_libraries(canop_unit_tests PRIVATE canop::canop kalypsso::config gtest)

add_test(
  NAME unit_tests
  COMMAND canop_unit_tests
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(unit_tests PROPERTIES LABELS unit)
