// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Monofluid.h
 * \brief Single phase Euler / Navier-Stokes model (canoP-legacy src/monofluid).
 *
 * Model interface used by SolverFiniteVolume (all members static, checked by check_model in
 * Variables.h):
 * - NCONS/NPRIM, variable indices, Cons/Prim state types, Params;
 * - registry of the variables (CONSERVATIVE, PRIMITIVE, EXTRA, velocity(k) and momentum(k) of
 *   the NVEL vectors): names of the outputs, rotations (Variables.h);
 * - cons_to_prim / prim_to_cons;
 * - hydro_invdt / cond_invdt / visc_invdt: inverse of the stable time step;
 * - riemann: left and right fluxes along IX (states are rotated), as the hyperbolic flux
 *   callbacks of canoP-legacy: FL is applied to the cell on the left of the face and FR to the
 *   cell on the right,
 *       U_left -= dt/dx FL,   U_right += dt/dx FR.
 *   They differ by the non-conservative products, which depend on the state of each cell
 *   (uL, uR); FL = FR for a conservative model;
 * - diffusion: diffusion flux along IX (states and gradients are rotated), the same for the
 *   two cells;
 * - physical_flux: physical flux along a direction (tests of the numerical fluxes);
 * - source: rate sources (w += dt S(q), in each stage of the time integration, q: state at the
 *   beginning of the stage) and instantaneous relaxations (after the time step, from qn);
 * - refine indicators and output fields.
 */
#ifndef CANOP_MODELS_MONOFLUID_H_
#define CANOP_MODELS_MONOFLUID_H_

#include <array>
#include <string>
#include <vector>

#include <models/common.h>
#include <models/Eos.h>
#include <models/Variables.h>

namespace canop
{

template <size_t DIM>
struct Monofluid
{
  static constexpr size_t dim = DIM;

  static constexpr const char * NAME = "monofluid";

  // the indices are enumerators: Kokkos::Array::operator[] takes its index by reference, and Cuda
  // does not allow a reference to a static constexpr member in device code

  // conservative variables
  enum : int { IM = 0 };  //!< mass per unit volume
  enum : int { IE = 1 };  //!< total energy per unit volume
  enum : int { IMV = 2 }; //!< momentum (IMV + d)
  static constexpr int NCONS = 2 + dim;

  // primitive variables
  enum : int { QM = 0 }; //!< mass per unit volume
  enum : int { QP = 1 }; //!< pressure
  enum : int { QT = 2 }; //!< temperature
  enum : int { QV = 3 }; //!< velocity (QV + d)
  static constexpr int NPRIM = 3 + dim;

  //! velocity vectors: first component in the primitive state and in the conservative state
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
  static constexpr std::array<Variable, 3> CONSERVATIVE{ { { "m", IM, false },
                                                           { "mE", IE, false },
                                                           { "mV", IMV, true } } };
  static constexpr std::array<Variable, 4> PRIMITIVE{
    { { "m", QM, false }, { "P", QP, false }, { "T", QT, false }, { "V", QV, true } }
  };
  static constexpr std::array<Variable, 0> EXTRA{};

  //! false: the left and right fluxes are equal (conservative model), only one is stored
  static constexpr bool HAS_NONCONSERVATIVE = false;

  using Cons = State<NCONS>;
  using Prim = State<NPRIM>;

  struct Params
  {
    Eos    eos;
    real_t gravity[3] = { 0, 0, 0 };
    int    lowmach_correction_enabled = 0;
    real_t K = 1.1;

    static Params
    read(Settings const & cm)
    {
      Params p;
      p.eos = Eos::read(cm, "eosFluid");
      p.gravity[IX] = cm.getReal("param", "gravity_x", 0.0);
      p.gravity[IY] = cm.getReal("param", "gravity_y", 0.0);
      p.gravity[IZ] = cm.getReal("param", "gravity_z", 0.0);
      p.lowmach_correction_enabled = cm.getInteger("param", "lowmach_correction_enabled", 0);
      p.K = cm.getReal("param", "K", 1.1);
      return p;
    }
  };

  static bool
  supports(HyperbolicFlux)
  {
    return true;
  }

  // ===================================================================
  //! set the pressure of a primitive state (poiseuille boundary condition)
  KOKKOS_INLINE_FUNCTION static void
  set_pressure(Prim & q, real_t P)
  {
    q[QP] = P;
  }

  KOKKOS_INLINE_FUNCTION static void
  cons_to_prim(Cons const & w, Prim & r, Params const & p)
  {
    real_t ekin = 0.0;
    r[QM] = w[IM];
    for (size_t d = 0; d < dim; ++d)
    {
      r[QV + d] = w[IMV + d] / w[IM];
      ekin += r[QV + d] * r[QV + d];
    }
    ekin *= 0.5;
    const real_t e = w[IE] / w[IM] - ekin;
    r[QP] = eos::pressure(r[QM], e, p.eos);
    r[QT] = eos::temperature(r[QM], e, p.eos);
  }

  KOKKOS_INLINE_FUNCTION static void
  prim_to_cons(Prim const & q, Cons & w, Params const & p)
  {
    real_t ekin = 0.0;
    w[IM] = q[QM];
    for (size_t d = 0; d < dim; ++d)
    {
      w[IMV + d] = q[QV + d] * q[QM];
      ekin += 0.5 * q[QV + d] * q[QV + d];
    }
    const real_t e = eos::eint(q[QM], q[QP], p.eos);
    w[IE] = q[QM] * (e + ekin);
  }

  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  hydro_invdt(Prim const & q, real_t dx, Params const & p)
  {
    const real_t c = eos::soundspeed(q[QM], q[QP], p.eos);
    real_t       V = 0.0;
    for (size_t d = 0; d < dim; ++d)
      V += c + Kokkos::fabs(q[QV + d]);
    return V / dx;
  }

  KOKKOS_INLINE_FUNCTION static real_t
  cond_invdt(Prim const & q, real_t dx, Params const & p)
  {
    return p.eos.kappa / (q[QM] * p.eos.Cv * dx * dx);
  }

  KOKKOS_INLINE_FUNCTION static real_t
  visc_invdt(Prim const & q, real_t dx, Params const & p)
  {
    return p.eos.mu / (q[QM] * dx * dx);
  }

  // ===================================================================
  // hyperbolic fluxes (canoP-legacy HyperbolicFluxMonofluid.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static real_t
  total_energy(Prim const & q, Params const & p)
  {
    real_t ekin = 0;
    for (size_t d = 0; d < dim; ++d)
      ekin += 0.5 * q[QM] * q[QV + d] * q[QV + d];
    return q[QM] * eos::eint(q[QM], q[QP], p.eos) + ekin;
  }

  KOKKOS_INLINE_FUNCTION static void
  flux_hllc(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t rl = ql[QM], pl = ql[QP], ul = ql[QV + IX];
    const real_t rr = qr[QM], pr = qr[QP], ur = qr[QV + IX];
    const real_t etotl = total_energy(ql, p);
    const real_t etotr = total_energy(qr, p);

    const real_t cfastl = eos::soundspeed(rl, pl, p.eos);
    const real_t cfastr = eos::soundspeed(rr, pr, p.eos);

    const real_t SL = Kokkos::fmin(ul, ur) - Kokkos::fmax(cfastl, cfastr);
    const real_t SR = Kokkos::fmax(ul, ur) + Kokkos::fmax(cfastl, cfastr);

    const real_t rcl = rl * (ul - SL);
    const real_t rcr = rr * (SR - ur);

    const real_t ustar = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl);
    const real_t ptotstar = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl);

    const real_t rstarl = rl * (SL - ul) / (SL - ustar);
    const real_t etotstarl = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar);
    const real_t rstarr = rr * (SR - ur) / (SR - ustar);
    const real_t etotstarr = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar);

    real_t ro, uo, ptoto, etoto;
    if (SL > 0.0)
    {
      ro = rl, uo = ul, ptoto = pl, etoto = etotl;
    }
    else if (ustar > 0.0)
    {
      ro = rstarl, uo = ustar, ptoto = ptotstar, etoto = etotstarl;
    }
    else if (SR > 0.0)
    {
      ro = rstarr, uo = ustar, ptoto = ptotstar, etoto = etotstarr;
    }
    else
    {
      ro = rr, uo = ur, ptoto = pr, etoto = etotr;
    }

    F[IM] += ro * uo;
    F[IMV + IX] += ro * uo * uo + ptoto;
    F[IE] += (etoto + ptoto) * uo;
    for (size_t d = 1; d < dim; ++d)
      F[IMV + d] += ro * uo * (uo > 0.0 ? ql[QV + d] : qr[QV + d]);
  }

  KOKKOS_INLINE_FUNCTION static void
  flux_allregime(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t rl = ql[QM], pl = ql[QP], ul = ql[QV + IX];
    const real_t rr = qr[QM], pr = qr[QP], ur = qr[QV + IX];
    const real_t al = rl * eos::soundspeed(rl, pl, p.eos);
    const real_t ar = rr * eos::soundspeed(rr, pr, p.eos);

    const real_t aface = p.K * Kokkos::fmax(al, ar);
    const real_t ustar = 0.5 * (ul + ur) - 0.5 * (pr - pl) / aface;
    real_t       theta = 1.;
    if (p.lowmach_correction_enabled)
      theta = Kokkos::fmin(Kokkos::fabs(ustar) / Kokkos::fmax(al / rl, ar / rr), 1.);
    const real_t pstar = 0.5 * (pl + pr) - 0.5 * (ur - ul) * aface * theta;

    // upwind state
    Prim const & qu = ustar > 0 ? ql : qr;
    const real_t ru = qu[QM];
    const real_t Eu = total_energy(qu, p);

    F[IM] += ru * ustar;
    for (size_t d = 0; d < dim; ++d)
      F[IMV + d] += ru * qu[QV + d] * ustar;
    F[IMV + IX] += pstar;
    F[IE] += Eu * ustar + pstar * ustar;
  }

  //! HLL flux (canoP-legacy used the perfect gas sound speed and energy, whatever the EOS)
  KOKKOS_INLINE_FUNCTION static void
  flux_hll(Prim const & ql, Prim const & qr, Params const & p, Cons & F)
  {
    const real_t pl = ql[QP], vl = ql[QV + IX];
    const real_t pr = qr[QP], vr = qr[QV + IX];
    const real_t cl = eos::soundspeed(ql[QM], pl, p.eos);
    const real_t cr = eos::soundspeed(qr[QM], pr, p.eos);

    const real_t SL = Kokkos::fmin(Kokkos::fmin(vl, vr) - Kokkos::fmax(cl, cr), 0.0);
    const real_t SR = Kokkos::fmax(Kokkos::fmax(vl, vr) + Kokkos::fmax(cl, cr), 0.0);

    Cons ul, ur, fl, fr;
    prim_to_cons(ql, ul, p);
    prim_to_cons(qr, ur, p);
    fl[IM] = ul[IMV + IX];
    fr[IM] = ur[IMV + IX];
    fl[IE] = vl * (ul[IE] + pl);
    fr[IE] = vr * (ur[IE] + pr);
    fl[IMV + IX] = ul[IMV + IX] * vl + pl;
    fr[IMV + IX] = ur[IMV + IX] * vr + pr;
    for (size_t d = 1; d < dim; ++d)
    {
      fl[IMV + d] = fl[IM] * ql[QV + d];
      fr[IMV + d] = fr[IM] * qr[QV + d];
    }

    for (int ivar = 0; ivar < NCONS; ++ivar)
      F[ivar] += (SR * fl[ivar] - SL * fr[ivar] + SR * SL * (ur[ivar] - ul[ivar])) / (SR - SL);
  }

  /**
   * Left and right hyperbolic fluxes along IX (states rotated), added to FL and FR. ql/qr are
   * the reconstructed face states, uL/uR the states of the left and right cells (unused here:
   * the model is conservative and FL = FR).
   */
  KOKKOS_INLINE_FUNCTION static void
  riemann(HyperbolicFlux type,
          Prim const &   ql,
          Prim const &   qr,
          Cons const &   /*uL*/,
          Cons const &   /*uR*/,
          Params const & p,
          Cons &         FL,
          Cons &         FR)
  {
    Cons F;
    for (int ivar = 0; ivar < NCONS; ++ivar)
      F[ivar] = 0;
    switch (type)
    {
      case HyperbolicFlux::HLL:
        flux_hll(ql, qr, p, F);
        break;
      case HyperbolicFlux::HLLC:
        flux_hllc(ql, qr, p, F);
        break;
      case HyperbolicFlux::ALLREGIME:
        flux_allregime(ql, qr, p, F);
        break;
      default:
        break;
    }
    for (int ivar = 0; ivar < NCONS; ++ivar)
    {
      FL[ivar] += F[ivar];
      FR[ivar] += F[ivar];
    }
  }

  // ===================================================================
  // diffusion fluxes (canoP-legacy DiffusionFluxMonofluid.cpp)
  // gl/gr: gradients of the primitive variables in each direction (rotated)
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
    if (type == DiffusionFlux::VISCOSITY)
    {
      viscous_flux(p.eos.mu, p.eos.eta, ql, qr, gl, gr, QV, F, IMV, IE, 1.0);
    }
    else if (type == DiffusionFlux::CONDUCTIVITY)
    {
      const real_t dT_dx = 0.5 * (gl[IX][QT] + gr[IX][QT]);
      F[IE] -= p.eos.kappa * dT_dx;
    }
  }

  /**
   * Newtonian viscous flux along IX, shared by every model. qv is the index of the velocity in the
   * primitive state, imv/ie the indices of momentum and energy in the conservative state, a the
   * volume fraction weight.
   */
  template <typename P, typename C>
  KOKKOS_INLINE_FUNCTION static void
  viscous_flux(real_t    mu,
               real_t    eta,
               P const & ql,
               P const & qr,
               P const   gl[dim],
               P const   gr[dim],
               int       qv,
               C &       F,
               int       imv,
               int       ie,
               real_t    a)
  {
    auto grad = [&](int dvel, int ddir) { return 0.5 * (gl[ddir][qv + dvel] + gr[ddir][qv + dvel]); };

    real_t div = 0;
    for (size_t d = 0; d < dim; ++d)
      div += grad(d, d);

    // tau_xx = 2 mu du/dx + eta div(V), tau_xd = mu (du/dd + dvd/dx)
    real_t tau[3];
    tau[IX] = 2. * mu * grad(IX, IX) + eta * div;
    for (size_t d = 1; d < dim; ++d)
      tau[d] = mu * (grad(IX, d) + grad(d, IX));

    for (size_t d = 0; d < dim; ++d)
    {
      const real_t vface = 0.5 * (ql[qv + d] + qr[qv + d]);
      F[imv + d] -= a * tau[d];
      F[ie] -= a * tau[d] * vface;
    }
  }

  // ===================================================================
  // physical flux
  // ===================================================================
  /**
   * Physical flux along dir of the state pf (the flux of the equations, used by the tests of the
   * numerical fluxes: consistency, upwinding); cc, the state of the cell, is not used.
   */
  KOKKOS_INLINE_FUNCTION static void
  physical_flux(int dir, Cons const & /*cc*/, Prim const & pf, Params const & p, Cons & flux)
  {
    Cons cf;
    prim_to_cons(pf, cf, p);
    const real_t u = pf[QV + dir];
    flux[IM] = cf[IM] * u;
    for (size_t d = 0; d < dim; ++d)
      flux[IMV + d] = cf[IMV + d] * u;
    flux[IE] = cf[IE] * u;
    flux[IMV + dir] += pf[QP];
    flux[IE] += pf[QP] * u;
  }

  // ===================================================================
  // source terms (canoP-legacy SourceTermMonofluid.cpp)
  // ===================================================================
  KOKKOS_INLINE_FUNCTION static void
  source(SourceTerm type, Prim const & q, Prim const & /*qnext*/, Cons & w, real_t dt, Params const & p)
  {
    if (type == SourceTerm::GRAVITY)
    {
      for (size_t d = 0; d < dim; ++d)
      {
        w[IMV + d] += p.gravity[d] * q[QM] * dt;
        w[IE] += p.gravity[d] * q[QM] * q[QV + d] * dt;
      }
    }
  }

  // ===================================================================
  // refinement indicators (canoP-legacy RefineConditionMonofluid.cpp)
  // ===================================================================
  static std::vector<std::string>
  refine_condition_names()
  {
    return { "m_gradient", "mV_gradient", "mE_gradient", "any_gradient" };
  }

  KOKKOS_INLINE_FUNCTION static real_t
  refine_indicator(int id, Cons const & a, Cons const & b)
  {
    real_t mV = 0;
    for (size_t d = 0; d < dim; ++d)
      mV = Kokkos::fmax(mV, scalar_gradient(a[IMV + d], b[IMV + d]));
    const real_t m = scalar_gradient(a[IM], b[IM]);
    const real_t mE = scalar_gradient(a[IE], b[IE]);
    switch (id)
    {
      case 0:
        return m;
      case 1:
        return mV;
      case 2:
        return mE;
      default:
        return Kokkos::fmax(Kokkos::fmax(mV, mE), m);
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

#endif // CANOP_MODELS_MONOFLUID_H_
