// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Model interface (models/Monofluid.h): conversions, rotations, consistency of the left and
 * right fluxes, stationary contacts, upwinding, diffusion fluxes.
 */
#include <type_traits>

#include "test_utils.h"

namespace canop
{
namespace test
{

template <typename Model>
class ModelTest : public ::testing::Test
{};

using Models =
  ::testing::Types<Monofluid<2>, Monofluid<3>, Bifluid5eq<2>, Bifluid5eq<3>, Bifluid7eq<2>, Bifluid7eq<3>>;
TYPED_TEST_SUITE(ModelTest, Models);

template <typename Model>
constexpr bool is_5eq = std::is_same_v<Model, Bifluid5eq<2>> or std::is_same_v<Model, Bifluid5eq<3>>;
template <typename Model>
constexpr bool is_7eq = std::is_same_v<Model, Bifluid7eq<2>> or std::is_same_v<Model, Bifluid7eq<3>>;

constexpr HyperbolicFlux ALL_FLUXES[] = { HyperbolicFlux::HLL, HyperbolicFlux::HLLC, HyperbolicFlux::ALLREGIME };

TYPED_TEST(ModelTest, ConsPrimRoundTrip)
{
  using Model = TypeParam;
  std::mt19937 g(1);
  const auto   p = ModelSetup<Model>::params();
  for (int i = 0; i < 200; ++i)
  {
    const auto           q = ModelSetup<Model>::prim(g);
    typename Model::Cons u, u2;
    typename Model::Prim q2;
    Model::prim_to_cons(q, u, p);
    Model::cons_to_prim(u, q2, p);
    Model::prim_to_cons(q2, u2, p);
    EXPECT_LT(rel_diff(u, u2), 1e-13);
  }
}

TYPED_TEST(ModelTest, RotationsAreInvolutions)
{
  using Model = TypeParam;
  std::mt19937 g(2);
  const auto   p = ModelSetup<Model>::params();
  for (int dir = 0; dir < Model::dim; ++dir)
  {
    auto                 q = ModelSetup<Model>::prim(g);
    typename Model::Cons u, ur, u2;
    Model::prim_to_cons(q, u, p);
    auto qr = q;
    rotate_prim<Model>(qr, dir);
    rotate_prim<Model>(qr, dir);
    EXPECT_EQ(rel_diff(q, qr), 0.0);
    ur = u;
    rotate_cons<Model>(ur, dir);
    rotate_cons<Model>(ur, dir);
    EXPECT_EQ(rel_diff(u, ur), 0.0);
    // the rotation commutes with the conversion
    qr = q;
    rotate_prim<Model>(qr, dir);
    Model::prim_to_cons(qr, u2, p);
    rotate_cons<Model>(u2, dir);
    EXPECT_LT(rel_diff(u, u2), 1e-14);
  }
}

/**
 * Consistency: for equal left and right states the left and right fluxes are equal and are the
 * physical flux of the model, and the non-conservative
 * transport of the volume fraction of the 5 equations model vanishes.
 */
TYPED_TEST(ModelTest, FluxConsistency)
{
  using Model = TypeParam;
  std::mt19937 g(3);
  for (HyperbolicFlux type : ALL_FLUXES)
  {
    if (not Model::supports(type))
      continue;
    const auto p = ModelSetup<Model>::params();
    for (real_t vscale : { 0.3, 20.0 })
      for (int i = 0; i < 50; ++i)
      {
        const auto           q = ModelSetup<Model>::prim(g, vscale);
        typename Model::Cons u, FL = zero<typename Model::Cons>(), FR = zero<typename Model::Cons>(), F;
        Model::prim_to_cons(q, u, p);
        Model::riemann(type, q, q, u, u, p, FL, FR);
        EXPECT_EQ(rel_diff(FL, FR), 0.0);
        Model::physical_flux(IX, u, q, p, F);
        if constexpr (is_5eq<Model>)
        {
          EXPECT_EQ(FL[Model::IAG], 0.0);
          F[Model::IAG] = 0;
        }
        EXPECT_LT(rel_diff(FL, F), 1e-12) << "flux " << int(type) << " vscale " << vscale;
      }
  }
}

template <typename Model>
void
check_supersonic_upwinding();

//! supersonic flow: HLL and HLLC fluxes are the flux of the upwind state
TYPED_TEST(ModelTest, SupersonicUpwinding)
{
  using Model = TypeParam;
  // the face volume fraction of the 7 equations model is not upwinded
  if constexpr (not is_7eq<Model>)
    check_supersonic_upwinding<Model>();
}

template <typename Model>
void
check_supersonic_upwinding()
{
  std::mt19937 g(4);
  for (HyperbolicFlux type : { HyperbolicFlux::HLL, HyperbolicFlux::HLLC })
  {
    if (not Model::supports(type))
      continue;
    const auto p = ModelSetup<Model>::params();
    for (real_t sign : { 1.0, -1.0 })
    {
      auto qL = ModelSetup<Model>::prim(g), qR = ModelSetup<Model>::prim(g);
      qL[Model::QV + IX] = sign * 30.0;
      qR[Model::QV + IX] = sign * 35.0;
      typename Model::Cons uL, uR, FL = zero<typename Model::Cons>(), FR = zero<typename Model::Cons>(), F;
      Model::prim_to_cons(qL, uL, p);
      Model::prim_to_cons(qR, uR, p);
      Model::riemann(type, qL, qR, uL, uR, p, FL, FR);
      auto const & qu = sign > 0 ? qL : qR;
      auto const & uu = sign > 0 ? uL : uR;
      Model::physical_flux(IX, uu, qu, p, F);
      auto Fc = sign > 0 ? FL : FR; // flux of the upwind cell
      if constexpr (is_5eq<Model>)
      {
        EXPECT_EQ(Fc[Model::IAG], 0.0);
        F[Model::IAG] = 0;
      }
      EXPECT_LT(rel_diff(Fc, F), 1e-12) << "flux " << int(type);
    }
  }
}

//! stationary contact (and material interface): preserved by the HLLC and all-regime fluxes
TYPED_TEST(ModelTest, StationaryContact)
{
  using Model = TypeParam;
  if constexpr (is_7eq<Model>)
    return;
  else
  {
    std::mt19937 g(5);
    const auto   p = ModelSetup<Model>::params();
    for (HyperbolicFlux type : { HyperbolicFlux::HLLC, HyperbolicFlux::ALLREGIME })
    {
      auto qL = ModelSetup<Model>::prim(g, 0.0), qR = ModelSetup<Model>::prim(g, 0.0);
      qR[Model::QP] = qL[Model::QP];
      typename Model::Cons uL, uR, FL = zero<typename Model::Cons>(), FR = zero<typename Model::Cons>();
      Model::prim_to_cons(qL, uL, p);
      Model::prim_to_cons(qR, uR, p);
      Model::riemann(type, qL, qR, uL, uR, p, FL, FR);
      const real_t P = qL[Model::QP];
      for (auto const & F : { FL, FR })
        for (int ivar = 0; ivar < Model::NCONS; ++ivar)
        {
          const real_t expected = ivar == Model::IMV + IX ? P : 0.0;
          EXPECT_NEAR(F[ivar], expected, 1e-14 * P) << "flux " << int(type) << " var " << ivar;
        }
    }
  }
}

//! viscous flux of a linear shear flow and conduction flux of a linear temperature profile
TYPED_TEST(ModelTest, DiffusionFluxes)
{
  using Model = TypeParam;
  constexpr size_t dim = Model::dim;
  std::mt19937     g(6);
  const auto       p = ModelSetup<Model>::params();
  const auto       q = ModelSetup<Model>::prim(g);
  using Prim = typename Model::Prim;
  const real_t a = 0.7, b = -1.3; // dvx/dy, dT/dx

  Prim grad[dim];
  for (size_t d = 0; d < dim; ++d)
    grad[d] = zero<Prim>();
  for (int k = 0; k < Model::NVEL; ++k)
    grad[IY][Model::velocity(k) + IX] = a;

  auto F = zero<typename Model::Cons>();
  Model::diffusion(DiffusionFlux::VISCOSITY, q, q, grad, grad, p, F);
  if constexpr (is_7eq<Model>)
  {
    const real_t ag = q[Model::QAG];
    EXPECT_NEAR(F[Model::IMGV + IY], -ag * p.eos_g.mu * a, 1e-15);
    EXPECT_NEAR(F[Model::IMLV + IY], -(1 - ag) * p.eos_l.mu * a, 1e-15);
    EXPECT_NEAR(F[Model::IEG], -ag * p.eos_g.mu * a * q[Model::QVG + IY], 1e-15);
    EXPECT_NEAR(F[Model::IMGV + IX], 0.0, 1e-15);
  }
  else
  {
    real_t mu = 0;
    if constexpr (is_5eq<Model>)
      mu = q[Model::QAG] * p.eos_g.mu + (1 - q[Model::QAG]) * p.eos_l.mu;
    else
      mu = p.eos.mu;
    EXPECT_NEAR(F[Model::IMV + IY], -mu * a, 1e-15);
    EXPECT_NEAR(F[Model::IE], -mu * a * q[Model::QV + IY], 1e-15);
    EXPECT_NEAR(F[Model::IMV + IX], 0.0, 1e-15);
  }

  for (size_t d = 0; d < dim; ++d)
    grad[d] = zero<Prim>();
  F = zero<typename Model::Cons>();
  if constexpr (is_7eq<Model>)
  {
    grad[IX][Model::QTG] = b;
    grad[IX][Model::QTL] = 2 * b;
    Model::diffusion(DiffusionFlux::CONDUCTIVITY, q, q, grad, grad, p, F);
    const real_t ag = q[Model::QAG];
    EXPECT_NEAR(F[Model::IEG], -ag * p.eos_g.kappa * b, 1e-15);
    EXPECT_NEAR(F[Model::IEL], -(1 - ag) * p.eos_l.kappa * 2 * b, 1e-15);
  }
  else
  {
    grad[IX][Model::QT] = b;
    Model::diffusion(DiffusionFlux::CONDUCTIVITY, q, q, grad, grad, p, F);
    real_t kappa = 0;
    if constexpr (is_5eq<Model>)
      kappa = q[Model::QAG] * p.eos_g.kappa + (1 - q[Model::QAG]) * p.eos_l.kappa;
    else
      kappa = p.eos.kappa;
    EXPECT_NEAR(F[Model::IE], -kappa * b, 1e-15);
  }
}

} // namespace test
} // namespace canop
