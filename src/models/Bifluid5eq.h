// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Bifluid5eq.h
 * \brief Two phase 5 equations model, pressure and velocity equilibrium
 *        (canoP-legacy src/bifluid5eq). See Monofluid.h for the model interface.
 */
#ifndef CANOP_MODELS_BIFLUID5EQ_H_
#define CANOP_MODELS_BIFLUID5EQ_H_

#include <models/Monofluid.h>

namespace canop
{

template <size_t DIM>
struct Bifluid5eq
{
  static constexpr size_t dim = DIM;

  static constexpr const char * NAME = "bifluid5eq";

  // the indices are enumerators: Kokkos::Array::operator[] takes its index by reference, and Cuda
  // does not allow a reference to a static constexpr member in device code

  // conservative variables
  enum : int { IMG = 0 };       //!< mass of gas per unit volume
  enum : int { IML = 1 };       //!< mass of liquid per unit volume
  enum : int { IMV = 2 };       //!< momentum (IMV + d)
  enum : int { IE = 2 + dim };  //!< total energy per unit volume
  enum : int { IAG = 3 + dim }; //!< gas volume fraction
  static constexpr int NCONS = 4 + dim;

  // primitive variables
  enum : int { QMG = 0 };
  enum : int { QML = 1 };
  enum : int { QP = 2 };
  enum : int { QT = 3 };
  enum : int { QAG = 4 };
  enum : int { QV = 5 };
  static constexpr int NPRIM = 5 + dim;

  static constexpr int NVEL = 1;
  KOKKOS_INLINE_FUNCTION static constexpr int
  velocity(int)
  {
    return QV;
  }
  KOKKOS_INLINE_FUNCTION static constexpr int
  momentum(int)
  {
    return IMV;
  }

  //! registry of the variables (names of canoP-legacy)
  static constexpr std::array<Variable, 5> CONSERVATIVE{
    { { "mg", IMG, false }, { "ml", IML, false }, { "mV", IMV, true }, { "mE", IE, false }, { "ag", IAG, false } }
  };
  static constexpr std::array<Variable, 6> PRIMITIVE{ { { "mg", QMG, false },
                                                        { "ml", QML, false },
                                                        { "P", QP, false },
                                                        { "T", QT, false },
                                                        { "ag", QAG, false },
                                                        { "V", QV, true } } };
  //! mixture density and gas mass fraction
  static constexpr std::array<Variable, 2> EXTRA{ { { "m", 0, false }, { "yg", 1, false } } };

  //! the left and right fluxes differ by the non-conservative transport of ag
  static constexpr bool HAS_NONCONSERVATIVE = true;

  using Cons = State<NCONS>;
  using Prim = State<NPRIM>;

  struct Params
  {
    Eos    eos_g;
    Eos    eos_l;
    real_t gravity[3] = { 0, 0, 0 };
    int    lowmach_correction_enabled = 0;
    real_t K = 1.1;

    static Params
    read(Settings const & cm)
    {
      Params p;
      p.eos_g = Eos::read(cm, "eos_g");
      p.eos_l = Eos::read(cm, "eos_l");
      p.gravity[IX] = cm.getReal("param", "gravity_x", 0.0);
      p.gravity[IY] = cm.getReal("param", "gravity_y", 0.0);
      p.gravity[IZ] = cm.getReal("param", "gravity_z", 0.0);
      p.lowmach_correction_enabled = cm.getInteger("param", "lowmach_correction_enabled", 0);
      p.K = cm.getReal("param", "K", 1.1);
      return p;
    }
  };

  static bool
  supports(HyperbolicFlux f)
  {
    return f != HyperbolicFlux::HLL;
  }

  // ===================================================================
  //! set the pressure of a primitive state (poiseuille boundary condition)
  KOKKOS_INLINE_FUNCTION static void
  set_pressure(Prim & q, real_t P)
  {
    q[QP] = P;
  }

  KOKKOS_INLINE_FUNCTION static void
  cons_to_prim(Cons const & c, Prim & q, Params const & p)
  {
    const real_t m = c[IMG] + c[IML];
    real_t       ekin = 0.0;
    q[QMG] = c[IMG];
    q[QML] = c[IML];
    q[QAG] = c[IAG];
    for (size_t d = 0; d < dim; ++d)
    {
      q[QV + d] = c[IMV + d] / m;
      ekin += q[QV + d] * q[QV + d];
    }
    ekin *= 0.5;
    const real_t e = c[IE] / m - ekin;
    q[QP] = eos::isobaric_pressure(e, q[QAG], q[QMG], q[QML], p.eos_g, p.eos_l);
    q[QT] = eos::isothermic_temperature(e, q[QAG], q[QMG], q[QML], p.eos_g, p.eos_l);
  }

  KOKKOS_INLINE_FUNCTION static void
  prim_to_cons(Prim const & q, Cons & c, Params const & p)
  {
    const real_t m = q[QMG] + q[QML];
    real_t       ekin = 0.0;
    c[IMG] = q[QMG];
    c[IML] = q[QML];
    c[IAG] = q[QAG];
    for (size_t d = 0; d < dim; ++d)
    {
      c[IMV + d] = q[QV + d] * m;
      ekin += 0.5 * q[QV + d] * q[QV + d];
    }
    const real_t e = eos::isobaric_eint(q[QP], q[QAG], q[QMG], q[QML], p.eos_g, p.eos_l);
    c[IE] = m * (e + ekin);
  }

  KOKKOS_INLINE_FUNCTION static real_t
  soundspeed(Prim const & q, Params const & p)
  {
    return eos::isobaric_soundspeed(q[QP], q[QAG], q[QMG], q[QML], p.eos_g, p.eos_l);
  }

  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  hydro_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t c = soundspeed(q, p);
    real_t       V = 0.0;
    for (size_t d = 0; d < dim; ++d)
      V += c + Kokkos::fabs(q[QV + d]);
    return V / dx;
  }

  KOKKOS_INLINE_FUNCTION static real_t
  cond_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t kappa = q[QAG] * p.eos_g.kappa + (1.0 - q[QAG]) * p.eos_l.kappa;
    const real_t yg = q[QMG] / (q[QMG] + q[QML]);
    const real_t Cv = yg * p.eos_g.Cv + (1.0 - yg) * p.eos_l.Cv;
    return kappa / ((q[QMG] + q[QML]) * Cv * dx * dx);
  }

  KOKKOS_INLINE_FUNCTION static real_t
  visc_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t mu = q[QAG] * p.eos_g.mu + (1.0 - q[QAG]) * p.eos_l.mu;
    return mu / ((q[QMG] + q[QML]) * dx * dx);
  }

  // ===================================================================
  // hyperbolic fluxes (canoP-legacy HyperbolicFluxBifluid5eq.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  total_energy(Prim const & q, Params const & p)
  {
    const real_t r = q[QMG] + q[QML];
    real_t       ekin = 0;
    for (size_t d = 0; d < dim; ++d)
      ekin += 0.5 * r * q[QV + d] * q[QV + d];
    return r * eos::isobaric_eint(q[QP], q[QAG], q[QMG], q[QML], p.eos_g, p.eos_l) + ekin;
  }

  /**
   * HLLC flux (conservative part, with ag* uo) and transport velocity uo of the
   * non-conservative product.
   */
  KOKKOS_INLINE_FUNCTION static real_t
  flux_hllc(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t rl = ql[QMG] + ql[QML], pl = ql[QP], ul = ql[QV + IX], al = ql[QAG];
    const real_t rr = qr[QMG] + qr[QML], pr = qr[QP], ur = qr[QV + IX], ar = qr[QAG];
    const real_t etotl = total_energy(ql, p);
    const real_t etotr = total_energy(qr, p);

    const real_t cfastl = soundspeed(ql, p);
    const real_t cfastr = soundspeed(qr, p);

    const real_t SL = Kokkos::fmin(ul, ur) - Kokkos::fmax(cfastl, cfastr);
    const real_t SR = Kokkos::fmax(ul, ur) + Kokkos::fmax(cfastl, cfastr);

    const real_t rcl = rl * (ul - SL);
    const real_t rcr = rr * (SR - ur);

    const real_t ustar = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl);
    const real_t ptotstar = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl);

    const real_t fl = (SL - ul) / (SL - ustar);
    const real_t fr = (SR - ur) / (SR - ustar);
    const real_t etotstarl = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar);
    const real_t etotstarr = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar);

    real_t mgo, mlo, uo, ago, ptoto, etoto;
    if (SL > 0.0)
    {
      mgo = ql[QMG], mlo = ql[QML], uo = ul, ago = al, ptoto = pl, etoto = etotl;
    }
    else if (ustar > 0.0)
    {
      mgo = ql[QMG] * fl, mlo = ql[QML] * fl, uo = ustar, ago = al, ptoto = ptotstar,
      etoto = etotstarl;
    }
    else if (SR > 0.0)
    {
      mgo = qr[QMG] * fr, mlo = qr[QML] * fr, uo = ustar, ago = ar, ptoto = ptotstar,
      etoto = etotstarr;
    }
    else
    {
      mgo = qr[QMG], mlo = qr[QML], uo = ur, ago = ar, ptoto = pr, etoto = etotr;
    }

    F[IMG] += mgo * uo;
    F[IML] += mlo * uo;
    F[IAG] += ago * uo;
    F[IMV + IX] += (mgo + mlo) * uo * uo + ptoto;
    F[IE] += (etoto + ptoto) * uo;
    for (size_t d = 1; d < dim; ++d)
      F[IMV + d] += (mgo + mlo) * uo * (uo > 0.0 ? ql[QV + d] : qr[QV + d]);
    return uo;
  }

  /**
   * All-regime flux (conservative part, with the upwind ag times u*) and transport velocity u*
   * of the non-conservative product.
   */
  KOKKOS_INLINE_FUNCTION static real_t
  flux_allregime(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t rl = ql[QMG] + ql[QML], pl = ql[QP], ul = ql[QV + IX];
    const real_t rr = qr[QMG] + qr[QML], pr = qr[QP], ur = qr[QV + IX];
    const real_t acl = rl * soundspeed(ql, p);
    const real_t acr = rr * soundspeed(qr, p);

    const real_t ustar = (acl * ul + acr * ur - (pr - pl)) / (acl + acr);
    real_t       theta = 1.;
    if (p.lowmach_correction_enabled)
      theta = Kokkos::fmin(Kokkos::fabs(ustar) / Kokkos::fmax(acl / rl, acr / rr), 1.);
    const real_t pstar = ((acr * pl + acl * pr) - acl * acr * (ur - ul) * theta) / (acl + acr);

    Prim const & qu = ustar > 0 ? ql : qr;
    const real_t ru = qu[QMG] + qu[QML];
    const real_t Eu = total_energy(qu, p);

    F[IMG] += qu[QMG] * ustar;
    F[IML] += qu[QML] * ustar;
    F[IAG] += qu[QAG] * ustar;
    for (size_t d = 0; d < dim; ++d)
      F[IMV + d] += ru * qu[QV + d] * ustar;
    F[IMV + IX] += pstar;
    F[IE] += Eu * ustar + pstar * ustar;
    return ustar;
  }

  /**
   * Left and right fluxes along IX (states rotated). The volume fraction is transported in non
   * conservative form, dag/dt + u dag/dx = 0: each cell gets the face flux ag* u minus its own
   * ag times u (canoP-legacy: fluxl.ag = ago uo - ucl.ag uo, fluxr.ag = ago uo - ucr.ag uo).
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
    Cons F;
    for (int ivar = 0; ivar < NCONS; ++ivar)
      F[ivar] = 0;
    real_t u = 0;
    if (type == HyperbolicFlux::HLLC)
      u = flux_hllc(ql, qr, p, F);
    else if (type == HyperbolicFlux::ALLREGIME)
      u = flux_allregime(ql, qr, p, F);
    for (int ivar = 0; ivar < NCONS; ++ivar)
    {
      FL[ivar] += F[ivar];
      FR[ivar] += F[ivar];
    }
    FL[IAG] -= uL[IAG] * u;
    FR[IAG] -= uR[IAG] * u;
  }

  // ===================================================================
  // diffusion fluxes (canoP-legacy DiffusionFluxBifluid5eq.cpp)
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
    auto mix = [&](Prim const & q, real_t vg, real_t vl) { return q[QAG] * vg + (1.0 - q[QAG]) * vl; };
    if (type == DiffusionFlux::VISCOSITY)
    {
      const real_t mu = 0.5 * (mix(ql, p.eos_g.mu, p.eos_l.mu) + mix(qr, p.eos_g.mu, p.eos_l.mu));
      const real_t eta =
        0.5 * (mix(ql, p.eos_g.eta, p.eos_l.eta) + mix(qr, p.eos_g.eta, p.eos_l.eta));
      Monofluid<dim>::viscous_flux(mu, eta, ql, qr, gl, gr, QV, F, IMV, IE, 1.0);
    }
    else if (type == DiffusionFlux::CONDUCTIVITY)
    {
      const real_t kappa =
        0.5 * (mix(ql, p.eos_g.kappa, p.eos_l.kappa) + mix(qr, p.eos_g.kappa, p.eos_l.kappa));
      const real_t dT_dx = 0.5 * (gl[IX][QT] + gr[IX][QT]);
      F[IE] -= kappa * dT_dx;
    }
  }

  // ===================================================================
  // physical flux
  // ===================================================================
  /**
   * Physical flux along dir of the state pf (the flux of the equations, used by the tests of the
   * numerical fluxes: consistency, upwinding). The volume fraction is transported by the velocity
   * of the cell state cc (non-conservative product).
   */
  KOKKOS_INLINE_FUNCTION static void
  physical_flux(int dir, Cons const & cc, Prim const & pf, Params const & p, Cons & flux)
  {
    Cons cf;
    prim_to_cons(pf, cf, p);
    const real_t u = pf[QV + dir];
    flux[IMG] = cf[IMG] * u;
    flux[IML] = cf[IML] * u;
    for (size_t d = 0; d < dim; ++d)
      flux[IMV + d] = cf[IMV + d] * u;
    flux[IE] = cf[IE] * u;
    flux[IMV + dir] += pf[QP];
    flux[IE] += pf[QP] * u;
    flux[IAG] = cc[IMV + dir] / (cc[IMG] + cc[IML]) * cf[IAG];
  }

  // ===================================================================
  // source terms (canoP-legacy SourceTermBifluid5eq.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static void
  source(SourceTerm type, Prim const & q, Prim const & /*qnext*/, Cons & w, real_t dt, Params const & p)
  {
    if (type == SourceTerm::GRAVITY)
    {
      const real_t m = q[QMG] + q[QML];
      for (size_t d = 0; d < dim; ++d)
      {
        w[IMV + d] += p.gravity[d] * m * dt;
        w[IE] += p.gravity[d] * m * q[QV + d] * dt;
      }
    }
  }

  // ===================================================================
  // refinement indicators (canoP-legacy RefineConditionBifluid5eq.cpp)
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
    const real_t mg = scalar_gradient(a[IMG], b[IMG]);
    const real_t ml = scalar_gradient(a[IML], b[IML]);
    const real_t mE = scalar_gradient(a[IE], b[IE]);
    real_t       mV = 0;
    for (size_t d = 0; d < dim; ++d)
      mV = Kokkos::fmax(mV, scalar_gradient(a[IMV + d], b[IMV + d]));
    switch (id)
    {
      case 0:
        return ag;
      case 1:
        return Kokkos::fmax(mg, ml);
      case 2:
        return mg;
      case 3:
        return ml;
      case 4:
        return mV;
      case 5:
        return mE;
      default:
        return Kokkos::fmax(Kokkos::fmax(Kokkos::fmax(mV, mE), Kokkos::fmax(mg, ml)), ag);
    }
  }

  // ===================================================================
  // derived output variables (EXTRA)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  extra_field(int k, Cons const & c, Prim const &, Params const &)
  {
    return k == 0 ? c[IMG] + c[IML] : c[IMG] / (c[IMG] + c[IML]);
  }
};

} // namespace canop

#endif // CANOP_MODELS_BIFLUID5EQ_H_
