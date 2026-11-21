// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Instantaneous pressure and velocity relaxations of the 7 equations model.
 */
#include "test_utils.h"

namespace canop
{
namespace test
{

template <typename Model>
class Relaxation : public ::testing::Test
{};

using Models7eq = ::testing::Types<Bifluid7eq<2>, Bifluid7eq<3>>;
TYPED_TEST_SUITE(Relaxation, Models7eq);

template <typename Model>
typename Model::Cons
relax(SourceTerm type, typename Model::Cons const & u, typename Model::Params const & p)
{
  typename Model::Prim q;
  Model::cons_to_prim(u, q, p);
  auto w = u;
  Model::source(type, q, q, w, 0.1, p);
  return w;
}

template <typename Model>
real_t
total_momentum(typename Model::Cons const & u, int d)
{
  return u[Model::IMGV + d] + u[Model::IMLV + d];
}

TYPED_TEST(Relaxation, Pressure)
{
  using Model = TypeParam;
  std::mt19937 g(7);
  const auto   p = ModelSetup<Model>::params();
  for (int i = 0; i < 50; ++i)
  {
    typename Model::Cons u;
    Model::prim_to_cons(ModelSetup<Model>::prim(g), u, p);
    const auto           w = relax<Model>(SourceTerm::PRESSURE_RELAXATION, u, p);
    typename Model::Prim q;
    Model::cons_to_prim(w, q, p);
    EXPECT_NEAR(q[Model::QPG], q[Model::QPL], 1e-10 * (q[Model::QPL] + p.eos_l.pinf));
    EXPECT_GT(q[Model::QAG], 0.0);
    EXPECT_LT(q[Model::QAG], 1.0);
    // masses and momenta are unchanged, the total energy is conserved
    EXPECT_EQ(w[Model::IMG], u[Model::IMG]);
    EXPECT_EQ(w[Model::IML], u[Model::IML]);
    for (int d = 0; d < Model::dim; ++d)
    {
      EXPECT_EQ(w[Model::IMGV + d], u[Model::IMGV + d]);
      EXPECT_EQ(w[Model::IMLV + d], u[Model::IMLV + d]);
    }
    const real_t E = u[Model::IEG] + u[Model::IEL];
    EXPECT_NEAR(w[Model::IEG] + w[Model::IEL], E, 1e-12 * std::abs(E));
    // a relaxed state is a fixed point
    const auto w2 = relax<Model>(SourceTerm::PRESSURE_RELAXATION, w, p);
    EXPECT_LT(rel_diff(w, w2), 1e-10);
  }
}

TYPED_TEST(Relaxation, Velocity)
{
  using Model = TypeParam;
  std::mt19937 g(8);
  const auto   p = ModelSetup<Model>::params();
  for (int i = 0; i < 50; ++i)
  {
    typename Model::Cons u;
    Model::prim_to_cons(ModelSetup<Model>::prim(g), u, p);
    const auto           w = relax<Model>(SourceTerm::VELOCITY_RELAXATION, u, p);
    typename Model::Prim q;
    Model::cons_to_prim(w, q, p);
    EXPECT_EQ(w[Model::IMG], u[Model::IMG]);
    EXPECT_EQ(w[Model::IML], u[Model::IML]);
    EXPECT_EQ(w[Model::IAG], u[Model::IAG]);
    for (int d = 0; d < Model::dim; ++d)
    {
      EXPECT_NEAR(q[Model::QVG + d], q[Model::QVL + d], 1e-14);
      EXPECT_NEAR(total_momentum<Model>(w, d), total_momentum<Model>(u, d), 1e-14);
    }
    const auto w2 = relax<Model>(SourceTerm::VELOCITY_RELAXATION, w, p);
    EXPECT_LT(rel_diff(w, w2), 1e-13);
  }
}

/**
 * The kinetic energy lost by the velocity relaxation heats the phases (canoP-legacy: the internal
 * energy of each phase changed by (V^2 - vk^2)/2 instead of (V - vk)^2/2 and the relaxation
 * removed sum_k mk (vk - V)^2 from the total energy).
 */
TYPED_TEST(Relaxation, VelocityConservesTotalEnergy)
{
  using Model = TypeParam;
  std::mt19937 g(9);
  const auto   p = ModelSetup<Model>::params();
  for (int i = 0; i < 50; ++i)
  {
    typename Model::Cons u;
    Model::prim_to_cons(ModelSetup<Model>::prim(g), u, p);
    const auto   w = relax<Model>(SourceTerm::VELOCITY_RELAXATION, u, p);
    const real_t E = u[Model::IEG] + u[Model::IEL];
    EXPECT_NEAR(w[Model::IEG] + w[Model::IEL], E, 1e-13 * std::abs(E));
    // the internal energy of each phase increases
    typename Model::Prim q0, q1;
    Model::cons_to_prim(u, q0, p);
    Model::cons_to_prim(w, q1, p);
    EXPECT_GE(q1[Model::QTG], q0[Model::QTG] - 1e-12);
    EXPECT_GE(q1[Model::QTL], q0[Model::QTL] - 1e-12);
  }
}

} // namespace test
} // namespace canop
