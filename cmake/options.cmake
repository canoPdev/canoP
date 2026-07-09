#
# Declare optional features
#

#
# numerics options
#
option(CANOP_ENABLE_SOLVER_GODUNOV_HYDRO
       "build canoP with Godunov hydro solver using MUSCL-Hancock" ON)
option(CANOP_ENABLE_SOLVER_GODUNOV_FIVE_EQ "build canoP with Godunov bifluid (5-equations) solver"
       ON)

#
# documentation related options
#
option(CANOP_BUILD_DOC "Enable / disable documentation build" OFF)

# documentation type - the only valid values are : doxygen and mkdocs
if(NOT CANOP_DOC)
  set(CANOP_DOC
      "doxygen"
      CACHE STRING "documentation type (doxygen or mkdocs)" FORCE)
  set_property(CACHE CANOP_DOC PROPERTY STRINGS "doxygen" "mkdocs")
endif()

# option(CANOP_ENABLE_UNIT_TESTING "Enable unit testing" OFF)
