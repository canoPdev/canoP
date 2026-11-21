// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MonofluidProblems.h
 * \brief Initial conditions of the monofluid model (canoP-legacy InitialConditionMonofluid.cpp).
 *
 * A problem provides available, Params, read(settings, domain) (the parameters of the problem,
 * with the names and default values of canoP-legacy) and initial_state(x, params) -> Prim.
 */
#ifndef CANOP_INIT_MONOFLUID_PROBLEMS_H_
#define CANOP_INIT_MONOFLUID_PROBLEMS_H_

#include <init/ProblemsCommon.h>
#include <models/Monofluid.h>

namespace canop
{

template <size_t dim>
struct MonofluidProblems
{
  using Model = Monofluid<dim>;
  using Prim = typename Model::Prim;

  KOKKOS_INLINE_FUNCTION static Prim
  zero()
  {
    Prim q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    return q;
  }

  //! Riemann problem along x (riemann_problem)
  struct RiemannProblem
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t x0;
      Prim   left, right;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      p.x0 = cm.getReal("riemann_problem", "x0", 0.5);
      p.left = zero();
      p.right = zero();
      p.left[Model::QM] = cm.getReal("riemann_problem", "m_left", 1.0);
      p.left[Model::QP] = cm.getReal("riemann_problem", "P_left", 0.4);
      p.right[Model::QM] = cm.getReal("riemann_problem", "m_right", 1.0);
      p.right[Model::QP] = cm.getReal("riemann_problem", "P_right", 0.4);
      // default: two rarefactions
      for (size_t d = 0; d < dim; ++d)
      {
        const real_t def = d == IX ? 2.0 : 0.0;
        p.left[Model::QV + d] = cm.getReal("riemann_problem", std::string("V") + AXES[d] + "_left", -def);
        p.right[Model::QV + d] = cm.getReal("riemann_problem", std::string("V") + AXES[d] + "_right", def);
      }
      for (size_t d = dim; d < 3; ++d)
      {
        cm.ignore("riemann_problem", std::string("V") + AXES[d] + "_left");
        cm.ignore("riemann_problem", std::string("V") + AXES[d] + "_right");
      }
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      return x[IX] < p.x0 ? p.left : p.right;
    }
  };

  //! circle (sphere) of high pressure (blast)
  struct Blast
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t xc[3], radius, m_in, P_in, m_out, P_out;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      for (int d = 0; d < 3; ++d)
        p.xc[d] = cm.getReal("blast", std::string(AXES[d]) + "_c", 0.5);
      p.radius = cm.getReal("blast", "radius", 0.25);
      p.m_in = cm.getReal("blast", "m_in", 1.0);
      p.P_in = cm.getReal("blast", "P_in", 10.0);
      p.m_out = cm.getReal("blast", "m_out", 1.2);
      p.P_out = cm.getReal("blast", "P_out", 1.0);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      const bool in = dist2<dim>(x, p.xc) < p.radius * p.radius;
      Prim       q = zero();
      q[Model::QM] = in ? p.m_in : p.m_out;
      q[Model::QP] = in ? p.P_in : p.P_out;
      return q;
    }
  };

  //! Gresho vortex at low Mach number (gresho)
  struct Gresho
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t xc, yc, m, mach;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      p.xc = cm.getReal("gresho", "x_c", 0.5);
      p.yc = cm.getReal("gresho", "y_c", 0.5);
      p.m = cm.getReal("gresho", "m", 1.0);
      p.mach = cm.getReal("gresho", "mach", 0.01);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      const real_t dxv = x[IX] - p.xc, dyv = x[IY] - p.yc;
      const real_t r = Kokkos::sqrt(dxv * dxv + dyv * dyv);
      const real_t theta = Kokkos::atan2(dyv, dxv);
      real_t       utheta, pressure;
      gresho_profile(r, p.m / (p.mach * p.mach), utheta, pressure);
      Prim q = zero();
      q[Model::QM] = p.m;
      q[Model::QP] = pressure;
      q[Model::QV + IX] = -utheta * Kokkos::sin(theta);
      q[Model::QV + IY] = utheta * Kokkos::cos(theta);
      return q;
    }
  };

  //! heavy fluid above a light one in hydrostatic equilibrium, perturbed (rayleigh_taylor)
  struct RayleighTaylor
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t     m_down, m_up, grav_x, x0, P0, amplitude, mode, width;
      int        random, seed;
      DomainInfo domain;
    };

    static Params
    read(Settings const & cm, DomainInfo const & domain)
    {
      Params p;
      p.m_down = cm.getReal("rayleigh_taylor", "m_down", 1.0);
      p.m_up = cm.getReal("rayleigh_taylor", "m_up", 2.0);
      p.grav_x = cm.getReal("param", "gravity_x", -0.1);
      p.x0 = cm.getReal("rayleigh_taylor", "x0", 1.5);
      p.P0 = cm.getReal("rayleigh_taylor", "P0", 1.0);
      p.random = cm.getInteger("rayleigh_taylor", "randomEnabled", 0);
      p.amplitude = cm.getReal("rayleigh_taylor", "amplitude", 0.01);
      p.mode = cm.getInteger("rayleigh_taylor", "perturb_mode", 1);
      p.width = cm.getReal("rayleigh_taylor", "perturb_width", 0.05);
      p.seed = cm.getInteger("rayleigh_taylor", "rand_seed", 12);
      p.domain = domain;
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      Prim q = zero();
      q[Model::QM] = x[IX] < p.x0 ? p.m_down : p.m_up;
      q[Model::QV + IX] =
        rayleigh_taylor_velocity<dim>(x, p.x0, p.amplitude, p.mode, p.width, p.random, p.seed, p.domain);
      q[Model::QP] = p.P0 + q[Model::QM] * p.grav_x * (x[IX] - p.x0);
      return q;
    }
  };

  //! channel at rest with a pressure gradient along x (poiseuille)
  struct Poiseuille
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t m0, P0, gradP;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      p.m0 = cm.getReal("poiseuille", "m0", 1.0);
      p.P0 = cm.getReal("poiseuille", "P0", 0.0240096);
      p.gradP = cm.getReal("poiseuille", "gradP", -8E-6);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      Prim q = zero();
      q[Model::QM] = p.m0;
      q[Model::QP] = p.P0 + p.gradP * x[IX];
      return q;
    }
  };

  //! Gaussian of density and pressure, for the thermal conduction (conduction)
  struct Conduction
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t xc[3], radius, m_c, P_c, m_out, P_out;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      for (int d = 0; d < 3; ++d)
        p.xc[d] = cm.getReal("conduction", std::string(AXES[d]) + "_c", 0.5);
      p.radius = cm.getReal("conduction", "radius", 0.1);
      p.m_c = cm.getReal("conduction", "m_c", 1.0);
      p.P_c = cm.getReal("conduction", "P_c", 100.0);
      p.m_out = cm.getReal("conduction", "m_out", 1.0);
      p.P_out = cm.getReal("conduction", "P_out", 1.0);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      const real_t g = Kokkos::exp(-dist2<dim>(x, p.xc) / (p.radius * p.radius));
      Prim         q = zero();
      q[Model::QM] = p.m_out + p.m_c * g;
      q[Model::QP] = p.P_out + p.P_c * g;
      return q;
    }
  };

  using UnderwaterExplosion = Unavailable<dim, Model>;
  using Jet = Unavailable<dim, Model>;
  using SquareTransport = Unavailable<dim, Model>;

  //! imposed state of a face (dirichlet boundary condition)
  static Prim
  read_dirichlet(Settings const & cm, int face)
  {
    const std::string fs = "face" + std::to_string(face) + ".";
    Prim              q = zero();
    q[Model::QM] = cm.getReal("dirichlet", fs + "m", 1.0);
    q[Model::QP] = cm.getReal("dirichlet", fs + "P", 1.0);
    for (size_t d = 0; d < dim; ++d)
      q[Model::QV + d] = cm.getReal("dirichlet", fs + "V" + AXES[d], 0.0);
    return q;
  }
};

} // namespace canop

#endif // CANOP_INIT_MONOFLUID_PROBLEMS_H_
