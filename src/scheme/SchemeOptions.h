// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file SchemeOptions.h
 * \brief Numerical options of the solver (canoP-legacy [simulation] and callback.scalar_limiter)
 *        and scalar limiters. The options of the physics (fluxes, sources, initial and boundary
 *        conditions, refinement criteria) are read by physics.
 */
#ifndef CANOP_SCHEME_SCHEME_OPTIONS_H_
#define CANOP_SCHEME_SCHEME_OPTIONS_H_

#include <string>
#include <stdexcept>

#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/enums.h>
#include <kalypsso/core/real_type.h>
#include <settings/Settings.h>

namespace canop
{

using kalypsso::real_t;

//! maximum number of variables of a model (conservative or primitive): size of the local states of
//! the kernels of the solver (the number of variables of the model is known at run time)
constexpr int MAX_VARIABLES = 32;
using State = Kokkos::Array<real_t, MAX_VARIABLES>;

// directions (kalypsso component indices)
using kalypsso::IX;
using kalypsso::IY;
using kalypsso::IZ;

//! scalar limiter (callback.scalar_limiter)
enum class Limiter : int
{
  MINMOD,
  MAXMOD,
  MC,
  SMART,
  SUPERBEE,
  SWEBY,
  CHARM,
  OSHER
};

//! name of an option value in the input file
template <typename E>
struct Named
{
  const char * name;
  E            value;
};

inline constexpr Named<Limiter> LIMITERS[] = { { "minmod", Limiter::MINMOD }, { "maxmod", Limiter::MAXMOD },
                                               { "mc", Limiter::MC },         { "smart", Limiter::SMART },
                                               { "superbee", Limiter::SUPERBEE }, { "sweby", Limiter::SWEBY },
                                               { "charm", Limiter::CHARM },   { "osher", Limiter::OSHER } };

//! value of a name of a table, or an error listing the valid names
template <typename E, size_t N>
E
from_name(Named<E> const (&table)[N], std::string const & name, std::string const & what)
{
  std::string valid;
  for (auto const & n : table)
  {
    if (name == n.name)
      return n.value;
    valid += std::string(valid.empty() ? "" : ", ") + n.name;
  }
  throw std::runtime_error(what + " = " + name + " is unknown (valid values: " + valid + ")");
}

/**
 * Numerical options of the solver, read from the [simulation] and [callback] sections
 * (canoP-legacy names).
 */
struct SchemeOptions
{
  int     space_order = 1;
  int     time_order = 1;
  real_t  cfl = 0.9;
  Limiter limiter = Limiter::MINMOD;

  static SchemeOptions
  read(Settings const & cm)
  {
    SchemeOptions o;
    o.space_order = cm.getInteger("simulation", "space_order", 1);
    o.time_order = cm.getInteger("simulation", "time_order", 1);
    if (o.space_order != 1 and o.space_order != 2)
      throw std::runtime_error("simulation.space_order = " + std::to_string(o.space_order) +
                               " is unknown (valid values: 1, 2 = MUSCL)");
    if (o.time_order != 1 and o.time_order != 2)
      throw std::runtime_error("simulation.time_order = " + std::to_string(o.time_order) +
                               " is unknown (valid values: 1 = Euler, 2 = Runge-Kutta 2)");
    o.cfl = cm.getReal("simulation", "cfl", 0.9);
    o.limiter = from_name(LIMITERS, cm.getString("callback", "scalar_limiter", "minmod"), "callback.scalar_limiter");
    return o;
  }
};

// =====================================================================
// scalar limiters (canoP-legacy shared/ScalarLimiter.cpp)
// =====================================================================
namespace limiter
{

constexpr real_t FUZZY_THRESHOLD = 1e-12;

KOKKOS_INLINE_FUNCTION bool
is_fuzzy_null(real_t a)
{
  return Kokkos::fabs(a) < FUZZY_THRESHOLD;
}

KOKKOS_INLINE_FUNCTION real_t
minmod(real_t ul, real_t ur)
{
  if (ul * ur < 0)
    return 0;
  return Kokkos::fabs(ul) < Kokkos::fabs(ur) ? ul : ur;
}

KOKKOS_INLINE_FUNCTION real_t
maxmod(real_t ul, real_t ur)
{
  if (ul * ur < 0)
    return 0;
  return Kokkos::fabs(ul) > Kokkos::fabs(ur) ? ul : ur;
}

/**
 * Limited slope from the left and right differences ul and ur.
 */
KOKKOS_INLINE_FUNCTION real_t
apply(Limiter type, real_t ul, real_t ur)
{
  switch (type)
  {
    case Limiter::MINMOD:
      return minmod(ul, ur);
    case Limiter::MAXMOD:
      return maxmod(ul, ur);
    case Limiter::MC:
      return minmod(2 * minmod(ul, ur), (ur + ul) / 2.);
    default:
      break;
  }

  if (is_fuzzy_null(ur) or is_fuzzy_null(ul))
    return 0;

  const real_t r = ul / ur;
  switch (type)
  {
    case Limiter::SMART:
      return Kokkos::fmax(0., Kokkos::fmin(Kokkos::fmin(2.0 * r, 0.25 + 0.75 * r), 4.)) * ur;
    case Limiter::SUPERBEE:
      return maxmod(minmod(2 * ul, ur), minmod(2 * ur, ul));
    case Limiter::SWEBY:
    {
      constexpr real_t beta = 1.5;
      return Kokkos::fmax(0., Kokkos::fmax(Kokkos::fmin(beta * r, 1.), Kokkos::fmin(r, beta))) * ur;
    }
    case Limiter::CHARM:
      return r * (3.0 * r + 1) / ((r + 1) * (r + 1)) * (r > 0) * ur;
    case Limiter::OSHER:
    {
      constexpr real_t beta = 1.5;
      return Kokkos::fmax(0., Kokkos::fmin(r, beta)) * ur;
    }
    default:
      return 0;
  }
}

} // namespace limiter

} // namespace canop

#endif // CANOP_SCHEME_SCHEME_OPTIONS_H_
