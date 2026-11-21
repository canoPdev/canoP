// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Equation of state and mixture closures (models/Eos.h).
 */
#include "test_utils.h"

namespace canop
{
namespace test
{

TEST(Eos, PressureInternalEnergyRoundTrip)
{
  for (Eos const & e : { perfect_gas(), stiffened_gas() })
    for (real_t rho : { 0.3, 1.0, 7.0 })
      for (real_t p : { 0.1, 1.0, 50.0 })
      {
        const real_t eint = eos::eint(rho, p, e);
        EXPECT_NEAR(eos::pressure(rho, eint, e), p, 1e-13 * (p + e.gamma * e.pinf));
      }
}

TEST(Eos, PerfectGasSoundSpeed)
{
  const Eos e = perfect_gas(1.4);
  EXPECT_NEAR(eos::soundspeed(2.0, 3.0, e), std::sqrt(1.4 * 3.0 / 2.0), 1e-15);
}

TEST(Eos, MixtureRoundTrip)
{
  const Eos eg = perfect_gas(1.4), el = stiffened_gas();
  for (real_t ag : { 0.01, 0.5, 0.99 })
    for (real_t p : { 0.1, 2.0 })
    {
      const real_t mg = ag * 0.7, ml = (1 - ag) * 3.0;
      const real_t eint = eos::isobaric_eint(p, ag, mg, ml, eg, el);
      EXPECT_NEAR(eos::isobaric_pressure(eint, ag, mg, ml, eg, el), p, 1e-12 * (p + el.pinf));
    }
}

//! a mixture with a single phase (ag = 1, ml = 0) is the pure gas
TEST(Eos, MixturePureGasLimit)
{
  const Eos    eg = stiffened_gas(), el = perfect_gas(1.4);
  const real_t rho = 1.3, p = 2.5;
  const real_t eint = eos::isobaric_eint(p, 1.0, rho, 0.0, eg, el);
  EXPECT_NEAR(eint, eos::eint(rho, p, eg), 1e-14 * std::abs(eint));
  EXPECT_NEAR(eos::isobaric_soundspeed(p, 1.0, rho, 0.0, eg, el), eos::soundspeed(rho, p, eg), 1e-14);
  EXPECT_NEAR(eos::isothermic_temperature(eint, 1.0, rho, 0.0, eg, el),
              eos::temperature(rho, eint, eg),
              1e-13);
}

} // namespace test
} // namespace canop
