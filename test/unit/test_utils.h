// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file test_utils.h
 * \brief Parameters and random states of the models for the unit tests.
 */
#ifndef CANOP_TEST_UTILS_H_
#define CANOP_TEST_UTILS_H_

#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include <models/Monofluid.h>
#include <models/Bifluid5eq.h>
#include <models/Bifluid7eq.h>

namespace canop
{
namespace test
{

//! perfect gas
inline Eos
perfect_gas(real_t gamma = 1.4)
{
  Eos e;
  e.gamma = gamma;
  e.Cv = 1.0;
  e.mu = 0.01;
  e.eta = 0.005;
  e.kappa = 0.02;
  return e;
}

//! Noble-Abel stiffened gas (every term of the equation of state)
inline Eos
stiffened_gas()
{
  Eos e;
  e.gamma = 3.0;
  e.pinf = 0.5;
  e.q = -0.2;
  e.b = 0.05;
  e.Cv = 2.0;
  e.mu = 0.03;
  e.eta = 0.01;
  e.kappa = 0.05;
  return e;
}

template <typename Model>
struct ModelSetup;

template <size_t dim>
struct ModelSetup<Monofluid<dim>>
{
  using Model = Monofluid<dim>;
  static typename Model::Params
  params(bool perfect = false)
  {
    typename Model::Params p;
    p.eos = perfect ? perfect_gas() : stiffened_gas();
    for (size_t d = 0; d < 3; ++d)
      p.gravity[d] = 0.1 * (d + 1);
    return p;
  }
  //! random primitive state, velocities scaled by vscale
  template <typename G>
  static typename Model::Prim
  prim(G & g, real_t vscale = 1.0)
  {
    std::uniform_real_distribution<real_t> u(0, 1);
    typename Model::Prim                   q;
    q[Model::QM] = 0.5 + u(g);
    q[Model::QP] = 0.5 + u(g);
    q[Model::QT] = 0;
    for (size_t d = 0; d < dim; ++d)
      q[Model::QV + d] = vscale * (2 * u(g) - 1);
    return q;
  }
};

template <size_t dim>
struct ModelSetup<Bifluid5eq<dim>>
{
  using Model = Bifluid5eq<dim>;
  static typename Model::Params
  params(bool perfect = false)
  {
    typename Model::Params p;
    p.eos_g = perfect_gas(1.4);
    p.eos_l = perfect ? perfect_gas(1.4) : stiffened_gas();
    for (size_t d = 0; d < 3; ++d)
      p.gravity[d] = 0.1 * (d + 1);
    return p;
  }
  template <typename G>
  static typename Model::Prim
  prim(G & g, real_t vscale = 1.0)
  {
    std::uniform_real_distribution<real_t> u(0, 1);
    typename Model::Prim                   q;
    const real_t                           ag = 0.1 + 0.8 * u(g);
    q[Model::QAG] = ag;
    q[Model::QMG] = ag * (0.5 + u(g));
    q[Model::QML] = (1 - ag) * (2.0 + u(g));
    q[Model::QP] = 0.5 + u(g);
    q[Model::QT] = 0;
    for (size_t d = 0; d < dim; ++d)
      q[Model::QV + d] = vscale * (2 * u(g) - 1);
    return q;
  }
};

template <size_t dim>
struct ModelSetup<Bifluid7eq<dim>>
{
  using Model = Bifluid7eq<dim>;
  static typename Model::Params
  params(bool perfect = false)
  {
    typename Model::Params p;
    p.eos_g = perfect_gas(1.4);
    p.eos_l = perfect ? perfect_gas(1.4) : stiffened_gas();
    for (size_t d = 0; d < 3; ++d)
      p.gravity[d] = 0.1 * (d + 1);
    return p;
  }
  template <typename G>
  static typename Model::Prim
  prim(G & g, real_t vscale = 1.0)
  {
    std::uniform_real_distribution<real_t> u(0, 1);
    typename Model::Prim                   q;
    const real_t                           ag = 0.1 + 0.8 * u(g);
    q[Model::QAG] = ag;
    q[Model::QMG] = ag * (0.5 + u(g));
    q[Model::QML] = (1 - ag) * (2.0 + u(g));
    q[Model::QPG] = 0.5 + u(g);
    q[Model::QPL] = 0.5 + u(g);
    q[Model::QTG] = 0;
    q[Model::QTL] = 0;
    for (size_t d = 0; d < dim; ++d)
    {
      q[Model::QVG + d] = vscale * (2 * u(g) - 1);
      q[Model::QVL + d] = vscale * (2 * u(g) - 1);
    }
    return q;
  }
};

//! max |a - b| / max(|a|, |b|, floor)
template <typename A>
real_t
rel_diff(A const & a, A const & b, real_t floor = 1e-300)
{
  real_t scale = floor, err = 0;
  for (size_t i = 0; i < a.size(); ++i)
  {
    scale = std::max(scale, std::max(std::abs(a[i]), std::abs(b[i])));
    err = std::max(err, std::abs(a[i] - b[i]));
  }
  return err / scale;
}

template <typename A>
A
zero()
{
  A a;
  for (auto & s : a)
    s = 0;
  return a;
}

} // namespace test
} // namespace canop

#endif // CANOP_TEST_UTILS_H_
