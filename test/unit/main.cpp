// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file main.cpp
 * \brief Entry point of the unit tests: initializes Kokkos and runs googletest.
 */
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

int
main(int argc, char * argv[])
{
  Kokkos::ScopeGuard guard(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
