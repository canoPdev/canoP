// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Bifluid5eqProblems.h
 * \brief Initial conditions of the 5 equations model (canoP-legacy InitialConditionBifluid5eq.cpp).
 *        See MonofluidProblems.h.
 */
#ifndef CANOP_INIT_BIFLUID5EQ_PROBLEMS_H_
#define CANOP_INIT_BIFLUID5EQ_PROBLEMS_H_

#include <init/ProblemsCommon.h>
#include <models/Bifluid5eq.h>

namespace canop
{

template <size_t dim>
struct Bifluid5eqProblems
{
  using Model = Bifluid5eq<dim>;
  using Prim = typename Model::Prim;

  //! state from the masses of the phases, the gas volume fraction and the pressure (at rest)
  KOKKOS_INLINE_FUNCTION static Prim
  state(real_t mg, real_t ml, real_t ag, real_t P)
  {
    Prim q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    q[Model::QMG] = mg;
    q[Model::QML] = ml;
    q[Model::QAG] = ag;
    q[Model::QP] = P;
    return q;
  }

  //! half gas, half liquid with ag = 0.5, at rest (canoP-legacy mixture test cases)
  KOKKOS_INLINE_FUNCTION static Prim
  half_mixture(real_t m, real_t P)
  {
    return state(0.5 * m, 0.5 * m, 0.5, P);
  }

  //! velocity of the face of a section (keys V<axis><suffix>)
  static void
  read_velocity(Settings const & cm, std::string const & section, std::string const & suffix, Prim & q)
  {
    for (size_t d = 0; d < dim; ++d)
      q[Model::QV + d] = cm.getReal(section, std::string("V") + AXES[d] + suffix, 0.0);
    for (size_t d = dim; d < 3; ++d)
      cm.ignore(section, std::string("V") + AXES[d] + suffix);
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
      for (int side = 0; side < 2; ++side)
      {
        const std::string sfx = side == 0 ? "_left" : "_right";
        Prim              q = state(cm.getReal("riemann_problem", "mg" + sfx, 1.0),
                       cm.getReal("riemann_problem", "ml" + sfx, 1.0),
                       cm.getReal("riemann_problem", "ag" + sfx, 0.5),
                       cm.getReal("riemann_problem", "P" + sfx, 1.0));
        read_velocity(cm, "riemann_problem", sfx, q);
        (side == 0 ? p.left : p.right) = q;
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
      const real_t m = x[IX] < p.x0 ? p.m_down : p.m_up;
      Prim         q = half_mixture(m, p.P0 + m * p.grav_x * (x[IX] - p.x0));
      q[Model::QV + IX] =
        rayleigh_taylor_velocity<dim>(x, p.x0, p.amplitude, p.mode, p.width, p.random, p.seed, p.domain);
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
      Params            p;
      p.xc[IX] = cm.getReal(uw, "x_c", 0.5);
      p.xc[IY] = cm.getReal(uw, "y_c", 0.375);
      p.xc[IZ] = cm.getReal(uw, "z_c", 0.5);
      p.radius = cm.getReal(uw, "radius", 0.05);
      p.y0 = cm.getReal(uw, "y0", 0.5);
      p.up = state(cm.getReal(uw, "mg_up", 1.27),
                   cm.getReal(uw, "ml_up", 0.0),
                   cm.getReal(uw, "ag_up", 1.0),
                   cm.getReal(uw, "P_up", 1.0E5));
      p.down = state(cm.getReal(uw, "mg_down", 0.0),
                     cm.getReal(uw, "ml_down", 1.0E3),
                     cm.getReal(uw, "ag_down", 0.0),
                     cm.getReal(uw, "P_down", 1.0E5));
      p.in = state(cm.getReal(uw, "mg_in", 1.27E3),
                   cm.getReal(uw, "ml_in", 0.0),
                   cm.getReal(uw, "ag_in", 1.0),
                   cm.getReal(uw, "P_in", 8.29E8));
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
      Params p;
      p.out = state(cm.getReal("jet", "mg_out", 856.2),
                    cm.getReal("jet", "ml_out", 0.0),
                    cm.getReal("jet", "ag_out", 1.0),
                    cm.getReal("jet", "P_out", 1.0E5));
      p.in = state(cm.getReal("jet", "mg_in", 0.0),
                   cm.getReal("jet", "ml_in", 170.65),
                   cm.getReal("jet", "ag_in", 0.0),
                   cm.getReal("jet", "P_in", 1.8E7));
      read_velocity(cm, "jet", "_in", p.in);
      p.face = cm.getInteger("jet", "face", 0);
      p.xc[IX] = cm.getReal("jet", "x_c", 0.0);
      p.xc[IY] = cm.getReal("jet", "y_c", 0.5);
      p.xc[IZ] = cm.getReal("jet", "z_c", 0.5);
      p.radius = cm.getReal("jet", "radius", 0.02);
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

  //! square of gas transported in a liquid at uniform velocity and pressure (Abgrall,
  //! square_transport)
  struct SquareTransport
  {
    static constexpr bool available = true;
    struct Params
    {
      real_t min[3], max[3], m_in, m_out, P, V[3];
    };

    static Params
    read(Settings const & cm, DomainInfo const &)
    {
      Params p;
      for (int d = 0; d < 3; ++d)
      {
        p.min[d] = cm.getReal("square_transport", std::string(AXES[d]) + "min", 0.2);
        p.max[d] = cm.getReal("square_transport", std::string(AXES[d]) + "max", 0.5);
      }
      p.m_in = cm.getReal("square_transport", "m_in", 2.0);
      p.m_out = cm.getReal("square_transport", "m_out", 1.0);
      p.P = cm.getReal("square_transport", "P", 10.0);
      p.V[IX] = cm.getReal("square_transport", "Vx", 0.5);
      p.V[IY] = cm.getReal("square_transport", "Vy", 0.25);
      p.V[IZ] = cm.getReal("square_transport", "Vz", 0.0);
      return p;
    }

    KOKKOS_INLINE_FUNCTION static Prim
    initial_state(XYZ<dim> const & x, Params const & p)
    {
      bool inside = true;
      for (size_t d = 0; d < dim; ++d)
        inside = inside and x[d] >= p.min[d] and x[d] < p.max[d];
      Prim q = state(inside ? p.m_in : 0.0, inside ? 0.0 : p.m_out, inside ? 1.0 : 0.0, p.P);
      for (size_t d = 0; d < dim; ++d)
        q[Model::QV + d] = p.V[d];
      return q;
    }
  };

  //! imposed state of a face (dirichlet boundary condition)
  static Prim
  read_dirichlet(Settings const & cm, int face)
  {
    const std::string fs = "face" + std::to_string(face) + ".";
    Prim              q = state(cm.getReal("dirichlet", fs + "mg", 1.0),
                   cm.getReal("dirichlet", fs + "ml", 0.0),
                   cm.getReal("dirichlet", fs + "ag", 0.0),
                   cm.getReal("dirichlet", fs + "P", 1.0));
    for (size_t d = 0; d < dim; ++d)
      q[Model::QV + d] = cm.getReal("dirichlet", fs + "V" + AXES[d], 0.0);
    return q;
  }
};

} // namespace canop

#endif // CANOP_INIT_BIFLUID5EQ_PROBLEMS_H_
