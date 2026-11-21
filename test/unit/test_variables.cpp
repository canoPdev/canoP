// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Registry of the variables of the models (models/Variables.h).
 */
#include <algorithm>
#include <set>

#include "test_utils.h"

namespace canop
{
namespace test
{

template <typename Model>
class VariablesTest : public ::testing::Test
{};

using Models =
  ::testing::Types<Monofluid<2>, Monofluid<3>, Bifluid5eq<2>, Bifluid5eq<3>, Bifluid7eq<2>, Bifluid7eq<3>>;
TYPED_TEST_SUITE(VariablesTest, Models);

template <typename V>
bool
contains(V const & v, std::string const & s)
{
  return std::find(v.begin(), v.end(), s) != v.end();
}

TYPED_TEST(VariablesTest, Names)
{
  using Model = TypeParam;
  static_assert(check_model<Model>());
  const auto cons = cons_names<Model>();
  ASSERT_EQ(cons.size(), size_t(Model::NCONS));
  // every output field once, the conservative variables first
  const auto              names = field_names<Model>();
  std::set<std::string> unique(names.begin(), names.end());
  EXPECT_EQ(unique.size(), names.size());
  for (int i = 0; i < Model::NCONS; ++i)
    EXPECT_EQ(names[i], cons[i]);
  // a criterion for every variable, the canoP-legacy ones first
  const auto crit = refine_criteria<Model>();
  const auto legacy = Model::refine_condition_names();
  for (size_t i = 0; i < legacy.size(); ++i)
    EXPECT_EQ(crit[i].first, legacy[i]);
  for (auto const & n : names)
    if (n.find("_x") == std::string::npos and n.find("_y") == std::string::npos and n.find("_z") == std::string::npos)
      EXPECT_NO_THROW(refine_criterion<Model>(n + "_gradient")) << n;
  EXPECT_THROW(refine_criterion<Model>("foo_gradient"), std::runtime_error);
}

TEST(Variables, NamesOfTheModels)
{
  EXPECT_EQ(cons_names<Monofluid<2>>(), (std::vector<std::string>{ "m", "mE", "mV_x", "mV_y" }));
  EXPECT_EQ(cons_names<Bifluid5eq<3>>(),
            (std::vector<std::string>{ "mg", "ml", "mV_x", "mV_y", "mV_z", "mE", "ag" }));
  EXPECT_EQ(cons_names<Bifluid7eq<2>>(),
            (std::vector<std::string>{ "mg", "mgVg_x", "mgVg_y", "mgEg", "ml", "mlVl_x", "mlVl_y", "mlEl", "ag" }));
  const auto f = field_names<Bifluid5eq<2>>();
  for (auto const & n : { "P", "T", "V_x", "V_y", "m", "yg" })
    EXPECT_TRUE(contains(f, n)) << n;
  const auto f7 = field_names<Bifluid7eq<3>>();
  for (auto const & n : { "Pg", "Tg", "Pl", "Tl", "Vg_z", "Vl_x" })
    EXPECT_TRUE(contains(f7, n)) << n;
}

TEST(Variables, FieldValues)
{
  using Model = Bifluid5eq<2>;
  std::mt19937 g(10);
  const auto   p = ModelSetup<Model>::params();
  const auto   q0 = ModelSetup<Model>::prim(g);
  Model::Cons  u;
  Model::Prim  q;
  Model::prim_to_cons(q0, u, p);
  Model::cons_to_prim(u, q, p);
  for (auto const & [name, ref] : fields<Model>())
  {
    const real_t v = field_value<Model>(ref, u, q, p);
    if (name == "m")
      EXPECT_EQ(v, u[Model::IMG] + u[Model::IML]);
    if (name == "P")
      EXPECT_EQ(v, q[Model::QP]);
    if (name == "mE")
      EXPECT_EQ(v, u[Model::IE]);
  }
}

TEST(Variables, RefineCriteria)
{
  using Model = Monofluid<2>;
  const auto legacy = refine_criterion<Model>("mV_gradient");
  EXPECT_EQ(legacy.legacy, 1);
  const auto P = refine_criterion<Model>("P_gradient");
  EXPECT_EQ(P.legacy, -1);
  EXPECT_TRUE(P.needs_primitive());
  EXPECT_EQ(P.index, Model::QP);
  const auto V = refine_criterion<Model>("V_gradient");
  EXPECT_EQ(V.ncomp, 2);
  // relative jump of the pressure
  Model::Prim qa = { 1.0, 1.0, 0.0, 0.0, 0.0 }, qb = { 1.0, 2.0, 0.0, 0.0, 0.0 };
  Model::Cons ua, ub;
  const auto  p = ModelSetup<Model>::params(true);
  Model::prim_to_cons(qa, ua, p);
  Model::prim_to_cons(qb, ub, p);
  EXPECT_NEAR(refine_indicator<Model>(P, ua, qa, ub, qb, p), 0.5, 1e-15);
  EXPECT_EQ(refine_indicator<Model>(refine_criterion<Model>("m_gradient"), ua, qa, ub, qb, p), 0.0);
}

} // namespace test
} // namespace canop
