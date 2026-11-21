// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Bifluid7eqProblems.h
 * \brief Initial conditions of the 7 equations model (canoP-legacy InitialConditionBifluid7eq.cpp).
 *        See MonofluidProblems.h.
 */
#ifndef CANOP_INIT_BIFLUID7EQ_PROBLEMS_H_
#define CANOP_INIT_BIFLUID7EQ_PROBLEMS_H_

#include <init/ProblemsCommon.h>
#include <models/Bifluid7eq.h>

namespace canop
{

template <size_t dim>
struct Bifluid7eqProblems
{
  using Model = Bifluid7eq<dim>;
  using Prim = typename Model::Prim;

  //! state from phase densities, volume fraction, pressures and a common velocity
  KOKKOS_INLINE_FUNCTION static Prim
  state(real_t rhog, real_t rhol, real_t ag, real_t Pg, real_t Pl, real_t const V[3])
  {
    Prim q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    q[Model::QAG] = ag;
    q[Model::QMG] = rhog * ag;
    q[Model::QML] = rhol * (1.0 - ag);
    q[Model::QPG] = Pg;
    q[Model::QPL] = Pl;
    for (size_t d = 0; d < dim; ++d)
    {
      q[Model::QVG + d] = V[d];
      q[Model::QVL + d] = V[d];
    }
    return q;
  }

  //! ag = 0.5, phase masses m/2, same pressure, at rest (canoP-legacy mixture test cases)
  KOKKOS_INLINE_FUNCTION static Prim
  half_mixture(real_t m, real_t P)
  {
    Prim q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    q[Model::QAG] = 0.5;
    q[Model::QMG] = 0.5 * m;
    q[Model::QML] = 0.5 * m;
    q[Model::QPG] = P;
    q[Model::QPL] = P;
    return q;
  }

  //! Riemann problem along x (riemann_problem): the two phases have the same density, pressure
  //! and velocity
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
      for (int side = 0; side < 2; ++side)
      {
        const std::string sfx = side == 0 ? "_left" : "_right";
        const real_t      m = cm.getReal("riemann_problem", "m" + sfx, 1.0);
        const real_t      P = cm.getReal("riemann_problem", "P" + sfx, 1.0);
        real_t            V[3];
        for (int d = 0; d < 3; ++d)
          V[d] = cm.getReal("riemann_problem", std::string("V") + AXES[d] + sfx, 0.0);
        (side == 0 ? p.left : p.right) = state(m, m, cm.getReal("riemann_problem", "ag" + sfx, 0.5), P, P, V);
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
      p.m_out = cm.getReal("blast", "m_out", 1.0);
      p.P_out = cm.getReal("blast", "P_out", 0.1);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      const bool in = dist2<dim>(x, p.xc) < p.radius * p.radius;
      return half_mixture(in ? p.m_in : p.m_out, in ? p.P_in : p.P_out);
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
      Prim q = half_mixture(p.m, pressure);
      q[Model::QVG + IX] = q[Model::QVL + IX] = -utheta * Kokkos::sin(theta);
      q[Model::QVG + IY] = q[Model::QVL + IY] = utheta * Kokkos::cos(theta);
      return q;
    }
  };

  /**
   * heavy fluid above a light one in hydrostatic equilibrium, perturbed (rayleigh_taylor): the
   * random perturbations of the two phases differ.
   */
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
      const real_t m = x[IX] < p.x0 ? p.m_down : p.m_up;
      Prim         q = half_mixture(m, p.P0 + m * p.grav_x * (x[IX] - p.x0));
      q[Model::QVG + IX] =
        rayleigh_taylor_velocity<dim>(x, p.x0, p.amplitude, p.mode, p.width, p.random, p.seed, p.domain);
      q[Model::QVL + IX] =
        rayleigh_taylor_velocity<dim>(x, p.x0, p.amplitude, p.mode, p.width, p.random, p.seed + 1, p.domain);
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
      return half_mixture(p.m0, p.P0 + p.gradP * x[IX]);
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
      return half_mixture(p.m_out + p.m_c * g, p.P_out + p.P_c * g);
    }
  };

  //! gas bubble at high pressure in water, below a layer of gas (underwater_explosion)
  struct UnderwaterExplosion
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t xc[3], radius, y0;
      Prim   up, down, in;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      const std::string uw = "underwater_explosion";
      const real_t      zero[3] = { 0, 0, 0 };
      Params            p;
      p.xc[IX] = cm.getReal(uw, "x_c", 0.5);
      p.xc[IY] = cm.getReal(uw, "y_c", 0.375);
      p.xc[IZ] = cm.getReal(uw, "z_c", 0.5);
      p.radius = cm.getReal(uw, "radius", 0.05);
      p.y0 = cm.getReal(uw, "y0", 0.5);
      p.up = state(cm.getReal(uw, "rhog_up", 1.27),
                   cm.getReal(uw, "rhol_up", 1.27),
                   cm.getReal(uw, "ag_up", 0.995),
                   cm.getReal(uw, "Pg_up", 1.0E5),
                   cm.getReal(uw, "Pl_up", 1.0E5),
                   zero);
      p.down = state(cm.getReal(uw, "rhog_down", 1.0E3),
                     cm.getReal(uw, "rhol_down", 1.0E3),
                     cm.getReal(uw, "ag_down", 0.005),
                     cm.getReal(uw, "Pg_down", 1.0E5),
                     cm.getReal(uw, "Pl_down", 1.0E5),
                     zero);
      p.in = state(cm.getReal(uw, "rhog_in", 1.27E3),
                   cm.getReal(uw, "rhol_in", 1.27E3),
                   cm.getReal(uw, "ag_in", 0.995),
                   cm.getReal(uw, "Pg_in", 8.29E8),
                   cm.getReal(uw, "Pl_in", 8.29E8),
                   zero);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      if (x[IY] < p.y0)
        return dist2<dim>(x, p.xc) < p.radius * p.radius ? p.in : p.down;
      return p.up;
    }
  };

  /**
   * Liquid jet entering a gas at rest through a disk of a face of the domain (jet): the gas is the
   * initial condition, the jet inlet a boundary condition (BoundaryConditions.h).
   */
  struct Jet
  {
    static constexpr bool available = true;
    struct Params
    {
      Prim   out, in; //!< gas at rest, inlet state
      int    face;
      real_t xc[3], radius;
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      const real_t zero[3] = { 0, 0, 0 };
      Params       p;
      p.out = state(cm.getReal("jet", "rhog_out", 856.2),
                    cm.getReal("jet", "rhol_out", 856.2),
                    cm.getReal("jet", "ag_out", 0.995),
                    cm.getReal("jet", "Pg_out", 1.0E5),
                    cm.getReal("jet", "Pl_out", 1.0E5),
                    zero);
      real_t Vin[3];
      for (int d = 0; d < 3; ++d)
        Vin[d] = cm.getReal("jet", std::string("V") + AXES[d] + "_in", 0.0);
      p.in = state(cm.getReal("jet", "rhog_in", 170.65),
                   cm.getReal("jet", "rhol_in", 170.65),
                   cm.getReal("jet", "ag_in", 0.005),
                   cm.getReal("jet", "Pg_in", 1.8E7),
                   cm.getReal("jet", "Pl_in", 1.8E7),
                   Vin);
      p.face = cm.getInteger("jet", "face", 0);
      p.xc[IX] = cm.getReal("jet", "x_c", 0.0);
      p.xc[IY] = cm.getReal("jet", "y_c", 0.5);
      p.xc[IZ] = cm.getReal("jet", "z_c", 0.5);
      p.radius = cm.getReal("jet", "radius", 0.05);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const &, Params const & p)
    {
      return p.out;
    }

    //! the jet enters through the face cells (centre x) within the radius, or holding its centre
    KOKKOS_INLINE_FUNCTION static bool
    in_jet(XYZ<dim> const & x, real_t dx, Params const & p)
    {
      bool centre_in_cell = true;
      for (size_t d = 0; d < dim; ++d)
        centre_in_cell = centre_in_cell and p.xc[d] >= x[d] - 0.5 * dx and p.xc[d] <= x[d] + 0.5 * dx;
      return dist2<dim>(x, p.xc) < p.radius * p.radius or centre_in_cell;
    }
  };

  using SquareTransport = Unavailable<dim, Model>;

  //! imposed state of a face (dirichlet boundary condition)
  static Prim
  read_dirichlet(Settings const & cm, int face)
  {
    const std::string fs = "face" + std::to_string(face) + ".";
    Prim              q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    q[Model::QAG] = cm.getReal("dirichlet", fs + "ag", 0.0);
    q[Model::QMG] = cm.getReal("dirichlet", fs + "mg", 1.0);
    q[Model::QML] = cm.getReal("dirichlet", fs + "ml", 1.0);
    q[Model::QPG] = cm.getReal("dirichlet", fs + "Pg", 1.0);
    q[Model::QPL] = cm.getReal("dirichlet", fs + "Pl", 1.0);
    for (size_t d = 0; d < dim; ++d)
    {
      q[Model::QVG + d] = cm.getReal("dirichlet", fs + "Vg" + AXES[d], 0.0);
      q[Model::QVL + d] = cm.getReal("dirichlet", fs + "Vl" + AXES[d], 0.0);
    }
    return q;
  }
};

} // namespace canop

#endif // CANOP_INIT_BIFLUID7EQ_PROBLEMS_H_
