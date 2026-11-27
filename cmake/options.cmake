#
# Declare optional features
#

#
# tests: unit tests (googletest, downloaded) and regression tests (python3 with numpy and h5py)
#
option(CANOP_ENABLE_TESTING "Build the unit tests and declare the regression tests (ctest)" OFF)

#
# parallel policy of the cell kernels: one team per block instead of a flat range over the cells
# (src/scheme/KernelUtils.h)
#
option(CANOP_BLOCK_TEAM_POLICY "Kernels over the cells with one Kokkos team per block" OFF)
