// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file SchemeOptions.h
 * \brief Numerical options of the solver (section `[simulation]`) and scalar limiters.
 *
 * The options of the physics (fluxes, sources, initial and boundary conditions, refinement
 * criteria) are read by the Python physics.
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

// directions (kalypsso component indices)
using kalypsso::IX;
using kalypsso::IY;
using kalypsso::IZ;

//! Scalar limiter of the slopes (`simulation.scalar_limiter`), see limiter::apply().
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

//! Name of an option value in the input file.
template <typename E>
struct Named
{
  const char * name;  //!< name in the input file
  E            value; //!< value
};

//! Names of the limiters in the input file.
inline constexpr Named<Limiter> LIMITERS[] = { { "minmod", Limiter::MINMOD }, { "maxmod", Limiter::MAXMOD },
                                               { "mc", Limiter::MC },         { "smart", Limiter::SMART },
                                               { "superbee", Limiter::SUPERBEE }, { "sweby", Limiter::SWEBY },
                                               { "charm", Limiter::CHARM },   { "osher", Limiter::OSHER } };

//! Value of a name of a table; throws std::runtime_error listing the valid names if unknown.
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

//! Numerical options of the solver, read from the section `[simulation]` of the input file.
struct SchemeOptions
{
  int     space_order = 1;           //!< 1: first order, 2: MUSCL reconstruction
  int     time_order = 1;            //!< 1: forward Euler, 2: SSP Runge-Kutta of order 2
  real_t  cfl = 0.9;                 //!< CFL number
  Limiter limiter = Limiter::MINMOD; //!< limiter of the slopes (space_order = 2)

  //! `gru_enabled`: all-regime GRU scheme for a sharp material colour (scheme/GRU.h), first order
  bool gru = false;
  //! `gru_coarsen`: draw among the children when coarsening across the interface (default: gru)
  bool gru_coarsen = false;
  //! `gru_omega0`, `gru_omega0_amr`: first values of the samples of the transport and of the AMR
  double gru_omega0 = 0.05, gru_omega0_amr = 0.35;
  //! The input file asked for space_order or time_order 2 with GRU (forced to 1).
  bool gru_forced_order = false;

  //! Read and check the options; throws std::runtime_error on an invalid value.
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
    o.limiter = from_name(LIMITERS, cm.getString("simulation", "scalar_limiter", "minmod"),
                          "simulation.scalar_limiter");

    o.gru = cm.getInteger("simulation", "gru_enabled", 0) != 0;
    o.gru_coarsen = cm.getInteger("simulation", "gru_coarsen", o.gru ? 1 : 0) != 0;
    o.gru_omega0 = cm.getReal("simulation", "gru_omega0", 0.05);
    o.gru_omega0_amr = cm.getReal("simulation", "gru_omega0_amr", 0.35);
    if (o.gru and (o.space_order != 1 or o.time_order != 1))
    {
      o.gru_forced_order = true;
      o.space_order = 1;
      o.time_order = 1;
    }
    return o;
  }
};

// =====================================================================
// scalar limiters
// =====================================================================
//! Scalar limiters of the slopes.
namespace limiter
{

//! Differences below this absolute value give a zero slope (limiters of the ratio r).
constexpr real_t FUZZY_THRESHOLD = 1e-12;

//! True if |a| < FUZZY_THRESHOLD.
KOKKOS_INLINE_FUNCTION bool
is_fuzzy_null(real_t a)
{
  return Kokkos::fabs(a) < FUZZY_THRESHOLD;
}

//! Argument of smaller absolute value, 0 if the signs differ.
KOKKOS_INLINE_FUNCTION real_t
minmod(real_t ul, real_t ur)
{
  if (ul * ur < 0)
    return 0;
  return Kokkos::fabs(ul) < Kokkos::fabs(ur) ? ul : ur;
}

//! Argument of larger absolute value, 0 if the signs differ.
KOKKOS_INLINE_FUNCTION real_t
maxmod(real_t ul, real_t ur)
{
  if (ul * ur < 0)
    return 0;
  return Kokkos::fabs(ul) > Kokkos::fabs(ur) ? ul : ur;
}

/**
 * \brief Limited slope of a cell from its left and right differences.
 *
 * \param type limiter
 * \param ul   left difference \f$ q_i - q_{i-1} \f$
 * \param ur   right difference \f$ q_{i+1} - q_i \f$
 *
 * minmod, maxmod and MC (monotonized central: minmod(2 minmod(ul, ur), (ul + ur) / 2)) use ul and
 * ur directly. The other limiters give 0 when \f$ |u_l| \f$ or \f$ |u_r| \f$ is below
 * FUZZY_THRESHOLD; smart, Sweby, charm and Osher are \f$ \phi(r)\,u_r \f$ with
 * \f$ r = u_l / u_r \f$ (\f$ \beta = 1.5 \f$ for Sweby and Osher). smart, charm and Osher
 * are not symmetric in (ul, ur); maxmod and charm are outside the second order TVD region.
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
