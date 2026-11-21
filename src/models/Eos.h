// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Eos.h
 * \brief Stiffened-gas (Noble-Abel) equation of state and mixture closures.
 *
 * Port of canoP-legacy shared/eos.h.
 */
#ifndef CANOP_MODELS_EOS_H_
#define CANOP_MODELS_EOS_H_

#include <string>

#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/real_type.h>
#include <settings/Settings.h>

namespace canop
{

using kalypsso::real_t;

/**
 * Parameters of a stiffened-gas / Noble-Abel equation of state, plus transport coefficients.
 */
struct Eos
{
  real_t gamma = 5.0 / 3.0; //!< adiabatic index
  real_t q = 0.0;           //!< heat bond
  real_t b = 0.0;           //!< covolume
  real_t pinf = 0.0;        //!< parameter for attractive interactions
  real_t Cv = 1.0;          //!< specific heat capacity at constant volume
  real_t qp = 0.0;          //!< parameter to compute the specific entropy
  real_t mu = 0.0;          //!< shear viscosity
  real_t eta = 0.0;         //!< bulk viscosity
  real_t kappa = 0.0;       //!< thermal conductivity

  /** Read the eos from section [param], keys <prefix>.gamma, <prefix>.Cv, ... */
  static Eos
  read(Settings const & config_map, std::string const & prefix)
  {
    Eos e;
    e.gamma = config_map.getReal("param", prefix + ".gamma", 1.666);
    e.Cv = config_map.getReal("param", prefix + ".Cv", 1.0);
    e.q = config_map.getReal("param", prefix + ".q", 0.0);
    e.b = config_map.getReal("param", prefix + ".b", 0.0);
    e.qp = config_map.getReal("param", prefix + ".qp", 0.0);
    e.pinf = config_map.getReal("param", prefix + ".pinf", 0.0);
    e.mu = config_map.getReal("param", prefix + ".mu", 0.0);
    e.eta = config_map.getReal("param", prefix + ".eta", 0.0);
    e.kappa = config_map.getReal("param", prefix + ".kappa", 0.0);
    return e;
  }
};

namespace eos
{

KOKKOS_INLINE_FUNCTION real_t
pressure(real_t rho, real_t eint, Eos const & e)
{
  return (e.gamma - 1.0) * (eint - e.q) / (1.0 / rho - e.b) - e.gamma * e.pinf;
}

KOKKOS_INLINE_FUNCTION real_t
temperature(real_t rho, real_t eint, Eos const & e)
{
  return ((eint - e.q) - (1.0 / rho - e.b) * e.pinf) / e.Cv;
}

KOKKOS_INLINE_FUNCTION real_t
soundspeed(real_t rho, real_t p, Eos const & e)
{
  return Kokkos::sqrt(e.gamma / (rho * rho) * (p + e.pinf) / (1.0 / rho - e.b));
}

KOKKOS_INLINE_FUNCTION real_t
eint(real_t rho, real_t p, Eos const & e)
{
  return (p + e.gamma * e.pinf) / (e.gamma - 1.0) * (1.0 / rho - e.b) + e.q;
}

/** Pressure of a mixture in pressure equilibrium (5 equations model). */
KOKKOS_INLINE_FUNCTION real_t
isobaric_pressure(real_t eint, real_t ag, real_t mg, real_t ml, Eos const & eg, Eos const & el)
{
  const real_t a0xsi0 = (ag - eg.b * mg) / (eg.gamma - 1.0);
  const real_t a1xsi1 = (1.0 - ag - el.b * ml) / (el.gamma - 1.0);
  const real_t xsi = a0xsi0 + a1xsi1;
  const real_t rhoq = mg * eg.q + ml * el.q;
  const real_t xsiGammaPinf = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf;
  return (((mg + ml) * eint - rhoq) - xsiGammaPinf) / xsi;
}

/** Sound speed of a mixture in pressure equilibrium (Wood-like closure of legacy). */
KOKKOS_INLINE_FUNCTION real_t
isobaric_soundspeed(real_t p, real_t ag, real_t mg, real_t ml, Eos const & eg, Eos const & el)
{
  const real_t a0xsi0 = (ag - eg.b * mg) / (eg.gamma - 1.0);
  const real_t a1xsi1 = (1.0 - ag - el.b * ml) / (el.gamma - 1.0);
  const real_t xsi0rho0cs20 = eg.gamma * (p + eg.pinf) / (eg.gamma - 1.0);
  const real_t xsi1rho1cs21 = el.gamma * (p + el.pinf) / (el.gamma - 1.0);
  const real_t xsi = a0xsi0 + a1xsi1;
  const real_t cs2 = (ag * xsi0rho0cs20 + (1.0 - ag) * xsi1rho1cs21) / ((mg + ml) * xsi);
  return Kokkos::sqrt(cs2);
}

/** Specific internal energy of a mixture in pressure equilibrium. */
KOKKOS_INLINE_FUNCTION real_t
isobaric_eint(real_t p, real_t ag, real_t mg, real_t ml, Eos const & eg, Eos const & el)
{
  const real_t a0xsi0 = (ag - eg.b * mg) / (eg.gamma - 1.0);
  const real_t a1xsi1 = (1.0 - ag - el.b * ml) / (el.gamma - 1.0);
  const real_t xsi = a0xsi0 + a1xsi1;
  const real_t rhoq = mg * eg.q + ml * el.q;
  const real_t xsiGammaPinf = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf;
  return (xsi * p + xsiGammaPinf + rhoq) / (mg + ml);
}

/** Temperature of a mixture in thermal equilibrium. */
KOKKOS_INLINE_FUNCTION real_t
isothermic_temperature(real_t eint,
                       real_t ag,
                       real_t mg,
                       real_t ml,
                       Eos const & eg,
                       Eos const & el)
{
  const real_t y = mg / (mg + ml);
  const real_t Cv = y * eg.Cv + (1.0 - y) * el.Cv;
  const real_t q = y * eg.q + (1.0 - y) * el.q;
  const real_t pinf = ag * eg.pinf + (1.0 - ag) * el.pinf;
  const real_t bpinf = y * eg.b * eg.pinf + (1.0 - y) * el.b * el.pinf;
  return (eint - q - pinf / (mg + ml) + bpinf) / Cv;
}

} // namespace eos

} // namespace canop

#endif // CANOP_MODELS_EOS_H_
