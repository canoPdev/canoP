#
# Declare optional features
#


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

#
# tests: unit tests (googletest, downloaded) and regression tests (python3 with numpy and h5py)
#
option(CANOP_ENABLE_TESTING "Build the unit tests and declare the regression tests (ctest)" OFF)

#
# parallel policy of the cell kernels: one team per block instead of a flat range over the cells
# (see src/scheme/KernelUtils.h, to be benchmarked on GPU)
#
option(CANOP_BLOCK_TEAM_POLICY "Kernels over the cells with one Kokkos team per block" OFF)

#
# physics written in Python with pykokkos (simulation.physics = pykokkos, see src/physics): needs
# Python >= 3.11 with pykokkos and pybind11 3.1.0, and the shared Kokkos library of pykokkos-base
# (-DKALYPSSO_CORE_KOKKOS_BUILD=OFF -DKokkos_ROOT=<install of Kokkos>)
#
option(CANOP_ENABLE_PYKOKKOS "Physics kernels written in Python with pykokkos (simulation.physics = pykokkos)" OFF)
