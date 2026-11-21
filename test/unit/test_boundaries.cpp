// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Ghost face states and gradients of the boundary conditions (init/BoundaryConditions.h).
 */
#include "test_utils.h"

#include <init/BoundaryConditions.h>

namespace canop
{
namespace test
{

template <typename Model>
class BoundaryTest : public ::testing::Test
{};

using Models =
  ::testing::Types<Monofluid<2>, Monofluid<3>, Bifluid5eq<2>, Bifluid5eq<3>, Bifluid7eq<2>, Bifluid7eq<3>>;
TYPED_TEST_SUITE(BoundaryTest, Models);

template <typename Model>
bool
is_velocity(int ivar, int * component)
{
  for (int k = 0; k < Model::NVEL; ++k)
    if (ivar >= Model::velocity(k) and ivar < Model::velocity(k) + int(Model::dim))
    {
      *component = ivar - Model::velocity(k);
      return true;
    }
  return false;
}

TYPED_TEST(BoundaryTest, GhostFaceStates)
{
  using Model = TypeParam;
  using BC = BoundaryConditions<Model::dim, Model>;
  std::mt19937 g(11);
  const auto   qin = ModelSetup<Model>::prim(g), qghost = ModelSetup<Model>::prim(g);
  for (int dir = 0; dir < int(Model::dim); ++dir)
  {
    typename Model::Prim q;
    BC::ghost_face_state(WallKind::OUTFLOW, dir, qin, qghost, q);
    EXPECT_EQ(rel_diff(q, qin), 0.0);
    BC::ghost_face_state(WallKind::IMPOSED, dir, qin, qghost, q);
    EXPECT_EQ(rel_diff(q, qghost), 0.0);
    for (WallKind kind : { WallKind::REFLECT, WallKind::NOSLIP })
    {
      BC::ghost_face_state(kind, dir, qin, qghost, q);
      for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      {
        int        d = -1;
        const bool reversed = is_velocity<Model>(ivar, &d) and (kind == WallKind::NOSLIP or d == dir);
        EXPECT_EQ(q[ivar], reversed ? -qin[ivar] : qin[ivar]) << ivar;
      }
    }
  }
}

/**
 * Mirror symmetry: the face average of the inside and ghost gradients is zero for the normal
 * gradients of the variables that keep their sign and for the transverse gradients of the
 * reversed velocities.
 */
TYPED_TEST(BoundaryTest, GhostGradients)
{
  using Model = TypeParam;
  constexpr size_t dim = Model::dim;
  using BC = BoundaryConditions<dim, Model>;
  using Prim = typename Model::Prim;
  std::mt19937 gen(12);
  const Prim   qc = ModelSetup<Model>::prim(gen);
  Prim         gin[dim], g[dim];
  for (size_t d = 0; d < dim; ++d)
    gin[d] = ModelSetup<Model>::prim(gen);
  const real_t dx = 0.1;
  for (int dir = 0; dir < int(dim); ++dir)
    for (bool upper : { false, true })
    {
      BC::ghost_gradients(WallKind::IMPOSED, dir, upper, dx, gin, qc, g);
      for (size_t d = 0; d < dim; ++d)
        EXPECT_EQ(rel_diff(g[d], zero<Prim>()), 0.0);
      BC::ghost_gradients(WallKind::IMPOSED_PRESSURE, dir, upper, dx, gin, qc, g);
      for (size_t d = 0; d < dim; ++d)
        EXPECT_EQ(rel_diff(g[d], gin[d]), 0.0);
      for (WallKind kind : { WallKind::OUTFLOW, WallKind::REFLECT, WallKind::NOSLIP })
      {
        BC::ghost_gradients(kind, dir, upper, dx, gin, qc, g);
        for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
          for (int d = 0; d < int(dim); ++d)
          {
            int        comp = -1;
            const bool vel = is_velocity<Model>(ivar, &comp);
            const bool reversed =
              vel and kind != WallKind::OUTFLOW and (kind == WallKind::NOSLIP or comp == dir);
            // derivative along the normal of a variable that keeps its sign, or along the face
            // of a reversed one: odd
            const bool odd = (d == dir) != reversed;
            real_t     expected = odd ? -gin[d][ivar] : gin[d][ivar];
            if (kind == WallKind::NOSLIP and vel and comp != dir and d == dir)
              expected = (upper ? 2 : -2) * (-qc[ivar]) / dx;
            EXPECT_EQ(g[d][ivar], expected) << int(kind) << " dir " << dir << " d " << d << " var " << ivar;
          }
      }
    }
}

TEST(Boundaries, WallKinds)
{
  EXPECT_EQ(wall_kind(BoundaryCondition::NEUMAN, 0, -1), WallKind::OUTFLOW);
  EXPECT_EQ(wall_kind(BoundaryCondition::DIRICHLET, 3, -1), WallKind::IMPOSED);
  EXPECT_EQ(wall_kind(BoundaryCondition::POISEUILLE, 1, -1), WallKind::IMPOSED_PRESSURE);
  EXPECT_EQ(wall_kind(BoundaryCondition::POISEUILLE, 2, -1), WallKind::NOSLIP);
  EXPECT_EQ(wall_kind(BoundaryCondition::JET, 0, 0), WallKind::JET);
  EXPECT_EQ(wall_kind(BoundaryCondition::JET, 1, 0), WallKind::REFLECT);
  EXPECT_EQ(wall_kind(BoundaryCondition::REFLECTIVE, 4, -1), WallKind::REFLECT);
}

} // namespace test
} // namespace canop
