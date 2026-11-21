// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file common.h
 * \brief Numerical options shared by every model (canoP-legacy [simulation] and [callback]),
 *        scalar limiters and refinement indicator helpers.
 */
#ifndef CANOP_MODELS_COMMON_H_
#define CANOP_MODELS_COMMON_H_

#include <string>
#include <stdexcept>

#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/enums.h>
#include <kalypsso/core/real_type.h>
#include <settings/Settings.h>

namespace canop
{

using kalypsso::real_t;

template <int N>
using State = Kokkos::Array<real_t, N>;

// directions (kalypsso component indices)
using kalypsso::IX;
using kalypsso::IY;
using kalypsso::IZ;

//! hyperbolic flux (callback.hydrodynamics_flux)
enum class HyperbolicFlux : int
{
  NONE,
  HLL,
  HLLC,
  ALLREGIME
};

//! diffusion flux (callback.viscosity_flux, callback.conductivity_flux)
enum class DiffusionFlux : int
{
  NONE,
  VISCOSITY,
  CONDUCTIVITY
};

//! source term (callback.gravity_term, callback.pressure_relaxation_term, ...)
enum class SourceTerm : int
{
  NONE,
  GRAVITY,             //!< rate source, in each stage of the time integration
  PRESSURE_RELAXATION, //!< instantaneous relaxation, after the time step
  VELOCITY_RELAXATION  //!< instantaneous relaxation, after the time step
};

//! instantaneous relaxation (projection on the equilibrium), or rate source S(U)
KOKKOS_INLINE_FUNCTION constexpr bool
is_relaxation(SourceTerm s)
{
  return s == SourceTerm::PRESSURE_RELAXATION or s == SourceTerm::VELOCITY_RELAXATION;
}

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

constexpr int NUM_SOURCE_SLOTS = 3; // gravity, pressure relaxation, velocity relaxation (in order)

//! name of an option value in the input file
template <typename E>
struct Named
{
  const char * name;
  E            value;
};

inline constexpr Named<HyperbolicFlux> HYPERBOLIC_FLUXES[] = { { "none", HyperbolicFlux::NONE },
                                                               { "hll_enabled", HyperbolicFlux::HLL },
                                                               { "hllc_enabled", HyperbolicFlux::HLLC },
                                                               { "allregime_enabled", HyperbolicFlux::ALLREGIME } };
inline constexpr Named<DiffusionFlux> DIFFUSION_FLUXES[] = { { "none", DiffusionFlux::NONE },
                                                             { "viscosity_enabled", DiffusionFlux::VISCOSITY },
                                                             { "conductivity_enabled", DiffusionFlux::CONDUCTIVITY } };
inline constexpr Named<SourceTerm>    SOURCE_TERMS[] = {
  { "none", SourceTerm::NONE },
  { "gravity_enabled", SourceTerm::GRAVITY },
  { "pressure_relaxation_enabled", SourceTerm::PRESSURE_RELAXATION },
  { "velocity_relaxation_enabled", SourceTerm::VELOCITY_RELAXATION }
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

template <typename E, size_t N>
const char *
name_of(Named<E> const (&table)[N], E value)
{
  for (auto const & n : table)
    if (n.value == value)
      return n.name;
  return "?";
}

/**
 * Numerical options, read from [simulation] and [callback] sections (canoP-legacy names).
 */
struct SchemeOptions
{
  int            space_order = 1;
  int            time_order = 1;
  real_t         cfl = 0.9;
  HyperbolicFlux hyperbolic = HyperbolicFlux::NONE;
  DiffusionFlux  viscosity = DiffusionFlux::NONE;
  DiffusionFlux  conductivity = DiffusionFlux::NONE;
  SourceTerm     sources[NUM_SOURCE_SLOTS] = { SourceTerm::NONE, SourceTerm::NONE, SourceTerm::NONE };
  Limiter        limiter = Limiter::MINMOD;

  KOKKOS_INLINE_FUNCTION bool
  has_diffusion() const
  {
    return viscosity != DiffusionFlux::NONE or conductivity != DiffusionFlux::NONE;
  }

  //! gradients are needed for the MUSCL reconstruction or for the diffusion fluxes
  KOKKOS_INLINE_FUNCTION bool
  need_slopes() const
  {
    return space_order == 2 or has_diffusion();
  }

  KOKKOS_INLINE_FUNCTION bool
  has_source(SourceTerm s) const
  {
    for (int i = 0; i < NUM_SOURCE_SLOTS; ++i)
      if (sources[i] == s)
        return true;
    return false;
  }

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
    o.hyperbolic = from_name(HYPERBOLIC_FLUXES, cm.getString("callback", "hydrodynamics_flux", "none"), "callback.hydrodynamics_flux");
    o.viscosity = from_name(DIFFUSION_FLUXES, cm.getString("callback", "viscosity_flux", "none"), "callback.viscosity_flux");
    o.conductivity =
      from_name(DIFFUSION_FLUXES, cm.getString("callback", "conductivity_flux", "none"), "callback.conductivity_flux");
    o.sources[0] = from_name(SOURCE_TERMS, cm.getString("callback", "gravity_term", "none"), "callback.gravity_term");
    o.sources[1] = from_name(
      SOURCE_TERMS, cm.getString("callback", "pressure_relaxation_term", "none"), "callback.pressure_relaxation_term");
    o.sources[2] = from_name(
      SOURCE_TERMS, cm.getString("callback", "velocity_relaxation_term", "none"), "callback.velocity_relaxation_term");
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

/**
 * Relative jump of a scalar between two neighbor cells, in [0, 1] (canoP-legacy scalar_gradient).
 */
KOKKOS_INLINE_FUNCTION real_t
scalar_gradient(real_t qi, real_t qj)
{
  real_t max = Kokkos::fmax(Kokkos::fabs(qi), Kokkos::fabs(qj));
  if (max < 0.001)
    return 0;
  max = Kokkos::fabs(qi - qj) / max;
  return Kokkos::fmax(Kokkos::fmin(max, 1.0), 0.0);
}

} // namespace canop

#endif // CANOP_MODELS_COMMON_H_
