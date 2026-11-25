// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file test_limiters.cpp
 * \brief Unit tests of the scalar limiters (scheme/SchemeOptions.h).
 */
#include <algorithm>
#include <cmath>

#include "test_utils.h"

namespace canop
{
namespace test
{

constexpr Limiter ALL_LIMITERS[] = { Limiter::MINMOD, Limiter::MAXMOD, Limiter::MC,    Limiter::SMART,
                                     Limiter::SUPERBEE, Limiter::SWEBY, Limiter::CHARM, Limiter::OSHER };

//! extrema: zero slope
TEST(Limiters, ZeroAtExtrema)
{
  for (Limiter l : ALL_LIMITERS)
    for (real_t a : { 0.1, 2.0 })
      for (real_t b : { 0.3, 5.0 })
      {
        EXPECT_EQ(limiter::apply(l, a, -b), 0.0) << int(l);
        EXPECT_EQ(limiter::apply(l, -a, b), 0.0) << int(l);
      }
}

//! linear data: the slope is exact
TEST(Limiters, ExactOnLinearData)
{
  for (Limiter l : ALL_LIMITERS)
    for (real_t a : { -3.0, -0.2, 0.7, 4.0 })
      EXPECT_NEAR(limiter::apply(l, a, a), a, 1e-15 * std::abs(a)) << int(l);
}

//! monotone data: the slope has the sign of the differences
TEST(Limiters, Sign)
{
  for (Limiter l : ALL_LIMITERS)
    for (real_t a : { 0.1, 1.0, 3.0 })
      for (real_t b : { 0.2, 1.5 })
      {
        EXPECT_GE(limiter::apply(l, a, b), 0.0) << int(l);
        EXPECT_LE(limiter::apply(l, -a, -b), 0.0) << int(l);
      }
}

//! second order TVD region of Sweby: |slope| <= 2 min(|ul|, |ur|)
TEST(Limiters, TVD)
{
  for (Limiter l : { Limiter::MINMOD, Limiter::MC, Limiter::SUPERBEE, Limiter::SWEBY, Limiter::OSHER })
    for (real_t a : { 0.1, 1.0, 3.0, 10.0 })
      for (real_t b : { 0.2, 1.5, 7.0 })
        EXPECT_LE(std::abs(limiter::apply(l, a, b)), 2 * std::min(a, b) * (1 + 1e-15)) << int(l);
}

//! symmetric limiters: the slope does not depend on the order of the differences
TEST(Limiters, Symmetric)
{
  for (Limiter l : { Limiter::MINMOD, Limiter::MAXMOD, Limiter::MC, Limiter::SUPERBEE })
    for (real_t a : { 0.1, 1.0, 3.0 })
      for (real_t b : { 0.2, 1.5 })
        EXPECT_EQ(limiter::apply(l, a, b), limiter::apply(l, b, a)) << int(l);
}

//! values for the differences (1, 3)
TEST(Limiters, Values)
{
  EXPECT_EQ(limiter::apply(Limiter::MINMOD, 1.0, 3.0), 1.0);
  EXPECT_EQ(limiter::apply(Limiter::MAXMOD, 1.0, 3.0), 3.0);
  EXPECT_EQ(limiter::apply(Limiter::MC, 1.0, 3.0), 2.0);
  EXPECT_EQ(limiter::apply(Limiter::SUPERBEE, 1.0, 3.0), 2.0);
}

} // namespace test
} // namespace canop
