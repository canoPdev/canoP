// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Bifluid7eq.h
 * \brief Two phase 7 equations Baer-Nunziato model (canoP-legacy src/bifluid7eq).
 *        See Monofluid.h for the model interface.
 */
#ifndef CANOP_MODELS_BIFLUID7EQ_H_
#define CANOP_MODELS_BIFLUID7EQ_H_

#include <models/Monofluid.h>

namespace canop
{

template <size_t DIM>
struct Bifluid7eq
{
  static constexpr size_t dim = DIM;

  static constexpr const char * NAME = "bifluid7eq";

  // the indices are enumerators: Kokkos::Array::operator[] takes its index by reference, and Cuda
  // does not allow a reference to a static constexpr member in device code

  // conservative variables
  enum : int { IMG = 0 };             //!< mass of gas per unit volume
  enum : int { IMGV = 1 };            //!< momentum of gas (IMGV + d)
  enum : int { IEG = 1 + dim };       //!< total energy of gas
  enum : int { IML = 2 + dim };       //!< mass of liquid per unit volume
  enum : int { IMLV = 3 + dim };      //!< momentum of liquid (IMLV + d)
  enum : int { IEL = 3 + 2 * dim };   //!< total energy of liquid
  enum : int { IAG = 4 + 2 * dim };   //!< gas volume fraction
  static constexpr int NCONS = 5 + 2 * dim;

  // primitive variables
  enum : int { QMG = 0 };
  enum : int { QVG = 1 };
  enum : int { QPG = 1 + dim };
  enum : int { QTG = 2 + dim };
  enum : int { QML = 3 + dim };
  enum : int { QVL = 4 + dim };
  enum : int { QPL = 4 + 2 * dim };
  enum : int { QTL = 5 + 2 * dim };
  enum : int { QAG = 6 + 2 * dim };
  static constexpr int NPRIM = 7 + 2 * dim;

  static constexpr int NVEL = 2;
  KOKKOS_INLINE_FUNCTION static constexpr int
  velocity(int k)
  {
    return k == 0 ? QVG : QVL;
  }
  KOKKOS_INLINE_FUNCTION static constexpr int
  momentum(int k)
  {
    return k == 0 ? IMGV : IMLV;
  }

  //! registry of the variables (names of canoP-legacy)
  static constexpr std::array<Variable, 7> CONSERVATIVE{ { { "mg", IMG, false },
                                                           { "mgVg", IMGV, true },
                                                           { "mgEg", IEG, false },
                                                           { "ml", IML, false },
                                                           { "mlVl", IMLV, true },
                                                           { "mlEl", IEL, false },
                                                           { "ag", IAG, false } } };
  static constexpr std::array<Variable, 9> PRIMITIVE{ { { "mg", QMG, false },
                                                        { "Vg", QVG, true },
                                                        { "Pg", QPG, false },
                                                        { "Tg", QTG, false },
                                                        { "ml", QML, false },
                                                        { "Vl", QVL, true },
                                                        { "Pl", QPL, false },
                                                        { "Tl", QTL, false },
                                                        { "ag", QAG, false } } };
  static constexpr std::array<Variable, 0> EXTRA{};

  //! the left and right fluxes differ by the non-conservative interface terms
  static constexpr bool HAS_NONCONSERVATIVE = true;

  using Cons = State<NCONS>;
  using Prim = State<NPRIM>;

  struct Params
  {
    Eos    eos_g;
    Eos    eos_l;
    real_t gravity[3] = { 0, 0, 0 };
    int    interface_mode = 1; //!< closure of the interface velocity and pressure

    static Params
    read(Settings const & cm)
    {
      Params p;
      p.eos_g = Eos::read(cm, "eos_g");
      p.eos_l = Eos::read(cm, "eos_l");
      p.gravity[IX] = cm.getReal("param", "gravity_x", 0.0);
      p.gravity[IY] = cm.getReal("param", "gravity_y", 0.0);
      p.gravity[IZ] = cm.getReal("param", "gravity_z", 0.0);
      p.interface_mode = cm.getInteger("param", "interface_mode", 1);
      return p;
    }
  };

  static bool
  supports(HyperbolicFlux f)
  {
    return f == HyperbolicFlux::HLL or f == HyperbolicFlux::NONE;
  }

  // ===================================================================
  //! set the pressure of a primitive state (poiseuille boundary condition)
  KOKKOS_INLINE_FUNCTION static void
  set_pressure(Prim & q, real_t P)
  {
    q[QPG] = P;
    q[QPL] = P;
  }

  KOKKOS_INLINE_FUNCTION static void
  cons_to_prim(Cons const & c, Prim & q, Params const & p)
  {
    real_t ekin_g = 0.0, ekin_l = 0.0;
    q[QMG] = c[IMG];
    q[QML] = c[IML];
    q[QAG] = c[IAG];
    for (size_t d = 0; d < dim; ++d)
    {
      q[QVG + d] = c[IMGV + d] / c[IMG];
      q[QVL + d] = c[IMLV + d] / c[IML];
      ekin_g += q[QVG + d] * q[QVG + d];
      ekin_l += q[QVL + d] * q[QVL + d];
    }
    const real_t eint_g = c[IEG] / c[IMG] - 0.5 * ekin_g;
    const real_t eint_l = c[IEL] / c[IML] - 0.5 * ekin_l;
    const real_t rho_g = q[QMG] / q[QAG];
    const real_t rho_l = q[QML] / (1.0 - q[QAG]);
    q[QPG] = eos::pressure(rho_g, eint_g, p.eos_g);
    q[QPL] = eos::pressure(rho_l, eint_l, p.eos_l);
    q[QTG] = eos::temperature(rho_g, eint_g, p.eos_g);
    q[QTL] = eos::temperature(rho_l, eint_l, p.eos_l);
  }

  KOKKOS_INLINE_FUNCTION static void
  prim_to_cons(Prim const & q, Cons & c, Params const & p)
  {
    real_t ekin_g = 0.0, ekin_l = 0.0;
    c[IMG] = q[QMG];
    c[IML] = q[QML];
    c[IAG] = q[QAG];
    for (size_t d = 0; d < dim; ++d)
    {
      c[IMGV + d] = q[QVG + d] * q[QMG];
      c[IMLV + d] = q[QVL + d] * q[QML];
      ekin_g += 0.5 * q[QVG + d] * q[QVG + d];
      ekin_l += 0.5 * q[QVL + d] * q[QVL + d];
    }
    const real_t rho_g = q[QMG] / q[QAG];
    const real_t rho_l = q[QML] / (1.0 - q[QAG]);
    c[IEG] = q[QMG] * (eos::eint(rho_g, q[QPG], p.eos_g) + ekin_g);
    c[IEL] = q[QML] * (eos::eint(rho_l, q[QPL], p.eos_l) + ekin_l);
  }

  // ===================================================================
  // interface pressure and velocity closures (canoP-legacy QdataBifluid7eq.h)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  interface_pressure(Cons const & u, Params const & p)
  {
    real_t eken1 = 0.0, eken2 = 0.0;
    for (size_t d = 0; d < dim; ++d)
    {
      eken1 += u[IMGV + d] * u[IMGV + d] / (u[IMG] * u[IMG]);
      eken2 += u[IMLV + d] * u[IMLV + d] / (u[IML] * u[IML]);
    }
    const real_t p1 = eos::pressure(u[IMG] / u[IAG], u[IEG] / u[IMG] - 0.5 * eken1, p.eos_g);
    const real_t p2 =
      eos::pressure(u[IML] / (1.0 - u[IAG]), u[IEL] / u[IML] - 0.5 * eken2, p.eos_l);
    switch (p.interface_mode)
    {
      case 1:
        return p2; // exact Baer-Nunziato model
      case 2:
        return p1;
      case 3:
      case 4:
        return u[IAG] * p1 + (1 - u[IAG]) * p2;
      default:
        return (p1 + p2) / 2;
    }
  }

  KOKKOS_INLINE_FUNCTION static real_t
  interface_velocity(Cons const & u, int dir, Params const & p)
  {
    const real_t u1 = u[IMGV + dir] / u[IMG];
    const real_t u2 = u[IMLV + dir] / u[IML];
    switch (p.interface_mode)
    {
      case 1:
        return u1; // exact Baer-Nunziato model
      case 2:
        return u2;
      case 3:
        return (u[IMG] * u1 + u[IML] * u2) / (u[IMG] + u[IML]);
      case 4:
        return u[IAG] * u1 + (1.0 - u[IAG]) * u2;
      default:
        return (u1 + u2) / 2;
    }
  }

  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  hydro_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t cg = eos::soundspeed(q[QMG] / q[QAG], q[QPG], p.eos_g);
    const real_t cl = eos::soundspeed(q[QML] / (1.0 - q[QAG]), q[QPL], p.eos_l);
    real_t       Vg = 0.0, Vl = 0.0;
    for (size_t d = 0; d < dim; ++d)
    {
      Vg += cg + Kokkos::fabs(q[QVG + d]);
      Vl += cl + Kokkos::fabs(q[QVL + d]);
    }
    return Kokkos::fmax(Vg / dx, Vl / dx);
  }

  KOKKOS_INLINE_FUNCTION static real_t
  cond_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t rho_g = q[QMG] / q[QAG];
    const real_t rho_l = q[QML] / (1.0 - q[QAG]);
    return Kokkos::fmax(p.eos_g.kappa / (rho_g * p.eos_g.Cv * dx * dx),
                        p.eos_l.kappa / (rho_l * p.eos_l.Cv * dx * dx));
  }

  KOKKOS_INLINE_FUNCTION static real_t
  visc_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t rho_g = q[QMG] / q[QAG];
    const real_t rho_l = q[QML] / (1.0 - q[QAG]);
    return Kokkos::fmax(p.eos_g.mu / (rho_g * dx * dx), p.eos_l.mu / (rho_l * dx * dx));
  }

  // ===================================================================
  // hyperbolic flux (canoP-legacy HyperbolicFluxBifluid7eq.cpp)
  // ===================================================================
  /**
   * HLL flux of the conservative part of the model, and volume fraction at the face used by the
   * non-conservative interface terms.
   */
  KOKKOS_INLINE_FUNCTION static real_t
  flux_hll(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t agl = ql[QAG], agr = qr[QAG];
    const real_t rgl = ql[QMG] / agl, rgr = qr[QMG] / agr;
    const real_t rll = ql[QML] / (1.0 - agl), rlr = qr[QML] / (1.0 - agr);
    const real_t ugl = ql[QVG + IX], ugr = qr[QVG + IX];
    const real_t ull = ql[QVL + IX], ulr = qr[QVL + IX];

    const real_t cgl = eos::soundspeed(rgl, ql[QPG], p.eos_g);
    const real_t cgr = eos::soundspeed(rgr, qr[QPG], p.eos_g);
    const real_t cll = eos::soundspeed(rll, ql[QPL], p.eos_l);
    const real_t clr = eos::soundspeed(rlr, qr[QPL], p.eos_l);

    const real_t SL = Kokkos::fmin(Kokkos::fmin(ugl - cgl, ugr - cgr), Kokkos::fmin(ull - cll, ulr - clr));
    const real_t SR = Kokkos::fmax(Kokkos::fmax(ugl + cgl, ugr + cgr), Kokkos::fmax(ull + cll, ulr + clr));

    // conservative states and physical fluxes (without the non-conservative terms)
    Cons ul, ur, fl, fr;
    prim_to_cons(ql, ul, p);
    prim_to_cons(qr, ur, p);
    for (int ivar = 0; ivar < NCONS; ++ivar)
    {
      fl[ivar] = 0;
      fr[ivar] = 0;
    }
    fl[IMG] = ul[IMGV + IX];
    fr[IMG] = ur[IMGV + IX];
    fl[IEG] = ugl * (ul[IEG] + agl * ql[QPG]);
    fr[IEG] = ugr * (ur[IEG] + agr * qr[QPG]);
    fl[IML] = ul[IMLV + IX];
    fr[IML] = ur[IMLV + IX];
    fl[IEL] = ull * (ul[IEL] + (1.0 - agl) * ql[QPL]);
    fr[IEL] = ulr * (ur[IEL] + (1.0 - agr) * qr[QPL]);
    for (size_t d = 0; d < dim; ++d)
    {
      fl[IMGV + d] = fl[IMG] * ql[QVG + d];
      fr[IMGV + d] = fr[IMG] * qr[QVG + d];
      fl[IMLV + d] = fl[IML] * ql[QVL + d];
      fr[IMLV + d] = fr[IML] * qr[QVL + d];
    }
    fl[IMGV + IX] += ql[QPG] * agl;
    fr[IMGV + IX] += qr[QPG] * agr;
    fl[IMLV + IX] += ql[QPL] * (1.0 - agl);
    fr[IMLV + IX] += qr[QPL] * (1.0 - agr);

    Cons flux;
    if (SL > 0.0 or SR < 0.0)
    {
      Cons const & f = SL > 0.0 ? fl : fr;
      flux = f;
      flux[IAG] = 0.0;
      // transverse momentum: upwind with the mass flux
      for (size_t d = 1; d < dim; ++d)
      {
        flux[IMGV + d] = flux[IMG] * (flux[IMG] > 0.0 ? ql[QVG + d] : qr[QVG + d]);
        flux[IMLV + d] = flux[IML] * (flux[IML] > 0.0 ? ql[QVL + d] : qr[QVL + d]);
      }
    }
    else
    {
      for (int ivar = 0; ivar < NCONS; ++ivar)
        flux[ivar] = (SR * fl[ivar] - SL * fr[ivar] + SR * SL * (ur[ivar] - ul[ivar])) / (SR - SL);
    }

    for (int ivar = 0; ivar < NCONS; ++ivar)
      F[ivar] += flux[ivar];

    return (SR * agl - SL * agr) / (SR - SL);
  }

  /**
   * Non-conservative interface terms of the Baer-Nunziato model seen by a cell of state u
   * (rotated), with alpha the volume fraction at the face: dag/dt + Ui dag/dx = 0,
   * d(mg ug)/dt + ... = Pi dag/dx, d(mg Eg)/dt + ... = Pi Ui dag/dx (and the opposite for the
   * liquid). They cancel in the mixture momentum and energy.
   */
  KOKKOS_INLINE_FUNCTION static void
  add_interface_terms(Cons & F, Cons const & u, real_t alpha, Params const & p)
  {
    const real_t Ui = interface_velocity(u, IX, p);
    const real_t Pi = interface_pressure(u, p);
    F[IAG] += alpha * Ui;
    F[IMGV + IX] -= alpha * Pi;
    F[IMLV + IX] += alpha * Pi;
    F[IEG] -= alpha * Pi * Ui;
    F[IEL] += alpha * Pi * Ui;
  }

  /**
   * Left and right fluxes along IX (states rotated): the HLL flux of the conservative part plus
   * the interface terms of the left cell (FL) or of the right cell (FR), with the interface
   * velocity and pressure of that cell (canoP-legacy fluxleft / fluxright).
   */
  KOKKOS_INLINE_FUNCTION static void
  riemann(HyperbolicFlux type,
          Prim const &   ql,
          Prim const &   qr,
          Cons const &   uL,
          Cons const &   uR,
          Params const & p,
          Cons &         FL,
          Cons &         FR)
  {
    if (type != HyperbolicFlux::HLL)
      return;
    Cons F;
    for (int ivar = 0; ivar < NCONS; ++ivar)
      F[ivar] = 0;
    const real_t alpha = flux_hll(ql, qr, p, F);
    for (int ivar = 0; ivar < NCONS; ++ivar)
    {
      FL[ivar] += F[ivar];
      FR[ivar] += F[ivar];
    }
    add_interface_terms(FL, uL, alpha, p);
    add_interface_terms(FR, uR, alpha, p);
  }

  // ===================================================================
  // diffusion fluxes (canoP-legacy DiffusionFluxBifluid7eq.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static void
  diffusion(DiffusionFlux type,
            Prim const &   ql,
            Prim const &   qr,
            Prim const     gl[dim],
            Prim const     gr[dim],
            Params const & p,
            Cons &         F)
  {
    const real_t agface = 0.5 * (ql[QAG] + qr[QAG]);
    const real_t alface = 0.5 * (1.0 - ql[QAG] + 1.0 - qr[QAG]);
    if (type == DiffusionFlux::VISCOSITY)
    {
      Monofluid<dim>::viscous_flux(p.eos_g.mu, p.eos_g.eta, ql, qr, gl, gr, QVG, F, IMGV, IEG, agface);
      Monofluid<dim>::viscous_flux(p.eos_l.mu, p.eos_l.eta, ql, qr, gl, gr, QVL, F, IMLV, IEL, alface);
    }
    else if (type == DiffusionFlux::CONDUCTIVITY)
    {
      const real_t dTg_dx = 0.5 * (gl[IX][QTG] + gr[IX][QTG]);
      const real_t dTl_dx = 0.5 * (gl[IX][QTL] + gr[IX][QTL]);
      F[IEG] -= agface * p.eos_g.kappa * dTg_dx;
      F[IEL] -= alface * p.eos_l.kappa * dTl_dx;
    }
  }

  // ===================================================================
  // physical flux
  // ===================================================================
  /**
   * Physical flux along dir of the state pf (the flux of the equations, used by the tests of the
   * numerical fluxes: consistency, upwinding), with the non-conservative products evaluated with
   * the interface velocity and pressure of the cell state cc.
   */
  KOKKOS_INLINE_FUNCTION static void
  physical_flux(int dir, Cons const & cc, Prim const & pf, Params const & p, Cons & flux)
  {
    Cons cf;
    prim_to_cons(pf, cf, p);
    const real_t ug = pf[QVG + dir], ul = pf[QVL + dir], ag = pf[QAG];
    flux[IMG] = cf[IMG] * ug;
    flux[IML] = cf[IML] * ul;
    for (size_t d = 0; d < dim; ++d)
    {
      flux[IMGV + d] = cf[IMGV + d] * ug;
      flux[IMLV + d] = cf[IMLV + d] * ul;
    }
    flux[IEG] = cf[IEG] * ug;
    flux[IEL] = cf[IEL] * ul;
    flux[IMGV + dir] += ag * pf[QPG];
    flux[IMLV + dir] += (1.0 - ag) * pf[QPL];
    flux[IEG] += ag * pf[QPG] * ug;
    flux[IEL] += (1.0 - ag) * pf[QPL] * ul;

    const real_t ui = interface_velocity(cc, dir, p);
    const real_t pi = interface_pressure(cc, p);
    flux[IAG] = ui * ag;
    flux[IMGV + dir] -= pi * ag;
    flux[IMLV + dir] += pi * ag;
    flux[IEG] -= pi * ui * ag;
    flux[IEL] += pi * ui * ag;
  }

  // ===================================================================
  // source terms (canoP-legacy SourceTermBifluid7eq.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static void
  source(SourceTerm type, Prim const & q, Prim const & qn, Cons & w, real_t dt, Params const & p)
  {
    if (type == SourceTerm::GRAVITY)
    {
      for (size_t d = 0; d < dim; ++d)
      {
        w[IMGV + d] += p.gravity[d] * q[QMG] * dt;
        w[IMLV + d] += p.gravity[d] * q[QML] * dt;
        w[IEG] += p.gravity[d] * q[QMG] * q[QVG + d] * dt;
        w[IEL] += p.gravity[d] * q[QML] * q[QVL + d] * dt;
      }
    }
    else if (type == SourceTerm::VELOCITY_RELAXATION)
    {
      // instantaneous relaxation towards the mass averaged velocity V: the kinetic energy lost,
      // (V - vk)^2 / 2 per unit mass, heats each phase (canoP-legacy: (V^2 - vk^2) / 2, which
      // does not conserve the total energy)
      real_t eking = 0, cinetg = 0, cinetl = 0;
      real_t Vrelax[3] = { 0, 0, 0 };
      for (size_t d = 0; d < dim; ++d)
      {
        Vrelax[d] = (qn[QMG] * qn[QVG + d] + qn[QML] * qn[QVL + d]) / (qn[QMG] + qn[QML]);
        eking += 0.5 * Vrelax[d] * Vrelax[d];
        cinetg += 0.5 * (Vrelax[d] - qn[QVG + d]) * (Vrelax[d] - qn[QVG + d]);
        cinetl += 0.5 * (Vrelax[d] - qn[QVL + d]) * (Vrelax[d] - qn[QVL + d]);
      }
      const real_t eintg = eos::eint(qn[QMG] / qn[QAG], qn[QPG], p.eos_g);
      const real_t eintl = eos::eint(qn[QML] / (1.0 - qn[QAG]), qn[QPL], p.eos_l);
      for (size_t d = 0; d < dim; ++d)
      {
        w[IMGV + d] = qn[QMG] * Vrelax[d];
        w[IMLV + d] = qn[QML] * Vrelax[d];
      }
      w[IEG] = qn[QMG] * (eintg + cinetg + eking);
      w[IEL] = qn[QML] * (eintl + cinetl + eking);
    }
    else if (type == SourceTerm::PRESSURE_RELAXATION)
    {
      // instantaneous relaxation towards a common pressure
      Eos const &  eg = p.eos_g;
      Eos const &  el = p.eos_l;
      const real_t ag = qn[QAG];
      const real_t al = 1.0 - qn[QAG];
      const real_t B = (ag - qn[QMG] * eg.b) / eg.gamma + (al - qn[QML] * el.b) / el.gamma;
      const real_t Ag = (qn[QPG] + eg.pinf) / eg.gamma * (ag - qn[QMG] * eg.b) / B;
      const real_t Al = (qn[QPL] + el.pinf) / el.gamma * (al - qn[QML] * el.b) / B;
      const real_t dA = Al - Ag - (el.pinf - eg.pinf);
      const real_t Prelax =
        0.5 * (Ag + Al - (eg.pinf + el.pinf)) + Kokkos::sqrt(0.25 * dA * dA + Ag * Al);

      const real_t rhog_relax =
        1.0 / (ag / qn[QMG] +
               (eg.b - ag / qn[QMG]) * (1.0 - (qn[QPG] + eg.pinf) / (Prelax + eg.pinf)) / eg.gamma);
      const real_t rhol_relax =
        1.0 / (al / qn[QML] +
               (el.b - al / qn[QML]) * (1.0 - (qn[QPL] + el.pinf) / (Prelax + el.pinf)) / el.gamma);

      real_t eking = 0, ekinl = 0;
      for (size_t d = 0; d < dim; ++d)
      {
        eking += 0.5 * qn[QVG + d] * qn[QVG + d];
        ekinl += 0.5 * qn[QVL + d] * qn[QVL + d];
      }
      w[IAG] = qn[QMG] / rhog_relax;
      w[IEG] = qn[QMG] * (eos::eint(rhog_relax, Prelax, eg) + eking);
      w[IEL] = qn[QML] * (eos::eint(rhol_relax, Prelax, el) + ekinl);
    }
  }

  // ===================================================================
  // refinement indicators (canoP-legacy RefineConditionBifluid7eq.cpp)
  // ===================================================================
  static std::vector<std::string>
  refine_condition_names()
  {
    return { "ag_gradient", "m_gradient", "mg_gradient", "ml_gradient",
             "mV_gradient", "mE_gradient", "any_gradient" };
  }

  KOKKOS_INLINE_FUNCTION static real_t
  refine_indicator(int id, Cons const & a, Cons const & b)
  {
    const real_t ag = scalar_gradient(a[IAG], b[IAG]);
    const real_t m = scalar_gradient(a[IMG] + a[IML], b[IMG] + b[IML]);
    const real_t mg = scalar_gradient(a[IMG], b[IMG]);
    const real_t ml = scalar_gradient(a[IML], b[IML]);
    const real_t mE = scalar_gradient(a[IEG] + a[IEL], b[IEG] + b[IEL]);
    real_t       mV = 0;
    for (size_t d = 0; d < dim; ++d)
      mV = Kokkos::fmax(mV,
                        scalar_gradient(a[IMGV + d] + a[IMLV + d], b[IMGV + d] + b[IMLV + d]));
    switch (id)
    {
      case 0:
        return ag;
      case 1:
        return m;
      case 2:
        return mg;
      case 3:
        return ml;
      case 4:
        return mV;
      case 5:
        return mE;
      default:
        return Kokkos::fmax(Kokkos::fmax(Kokkos::fmax(m, mg), Kokkos::fmax(ml, mV)),
                            Kokkos::fmax(mE, ag));
    }
  }

  // ===================================================================
  // derived output variables (EXTRA): none
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  extra_field(int, Cons const &, Prim const &, Params const &)
  {
    return 0;
  }
};

} // namespace canop

#endif // CANOP_MODELS_BIFLUID7EQ_H_
