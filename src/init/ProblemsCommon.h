// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file ProblemsCommon.h
 * \brief Names of the initial conditions (callback.initial_condition) and boundary conditions
 *        (callback.boundary_condition) of canoP-legacy, and helpers shared by the problems.
 *
 * The initial conditions of each model are in <Model>Problems.h (one struct per problem, see
 * InitialConditions.h), the boundary conditions in BoundaryConditions.h.
 */
#ifndef CANOP_INIT_PROBLEMS_COMMON_H_
#define CANOP_INIT_PROBLEMS_COMMON_H_

#include <string>
#include <stdexcept>

#include <models/common.h>
#include <models/Variables.h>
#include <settings/Settings.h>

namespace canop
{

//! initial conditions of canoP-legacy (not every model implements every problem)
enum class InitialCondition : int
{
  RIEMANN_PROBLEM,
  BLAST,
  GRESHO,
  RAYLEIGH_TAYLOR,
  POISEUILLE,
  CONDUCTION,
  UNDERWATER_EXPLOSION,
  JET,
  SQUARE_TRANSPORT
};

inline constexpr Named<InitialCondition> INITIAL_CONDITIONS[] = {
  { "riemann_problem", InitialCondition::RIEMANN_PROBLEM },
  { "blast", InitialCondition::BLAST },
  { "gresho", InitialCondition::GRESHO },
  { "rayleigh_taylor", InitialCondition::RAYLEIGH_TAYLOR },
  { "poiseuille", InitialCondition::POISEUILLE },
  { "conduction", InitialCondition::CONDUCTION },
  { "underwater_explosion", InitialCondition::UNDERWATER_EXPLOSION },
  { "jet", InitialCondition::JET },
  { "square_transport", InitialCondition::SQUARE_TRANSPORT }
};

inline InitialCondition
initial_condition_from_name(std::string const & name)
{
  return from_name(INITIAL_CONDITIONS, name, "callback.initial_condition");
}

//! boundary conditions of canoP-legacy (the same on every face)
enum class BoundaryCondition : int
{
  DIRICHLET,
  NEUMAN,
  REFLECTIVE,
  NOSLIP,
  POISEUILLE,
  JET
};

inline constexpr Named<BoundaryCondition> BOUNDARY_CONDITIONS[] = {
  { "dirichlet", BoundaryCondition::DIRICHLET }, { "neuman", BoundaryCondition::NEUMAN },
  { "reflective", BoundaryCondition::REFLECTIVE }, { "noslip", BoundaryCondition::NOSLIP },
  { "poiseuille", BoundaryCondition::POISEUILLE }, { "jet", BoundaryCondition::JET }
};

inline BoundaryCondition
boundary_condition_from_name(std::string const & name)
{
  return from_name(BOUNDARY_CONDITIONS, name, "callback.boundary_condition");
}

constexpr int NUM_FACES_MAX = 6;

//! uniform pseudo random number in [0, 1) from integer coordinates (replaces rand())
KOKKOS_INLINE_FUNCTION real_t
hash_uniform(uint64_t a, uint64_t b, uint64_t c, uint64_t seed)
{
  uint64_t h = seed * 0x9E3779B97F4A7C15ull;
  h ^= a + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h ^= b + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h ^= c + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  return static_cast<real_t>(h >> 11) / static_cast<real_t>(1ull << 53);
}

template <size_t dim>
using XYZ = Kokkos::Array<real_t, dim>;

template <size_t dim>
KOKKOS_INLINE_FUNCTION real_t
dist2(XYZ<dim> const & x, real_t const xc[3])
{
  real_t d2 = 0;
  for (size_t d = 0; d < dim; ++d)
    d2 += (x[d] - xc[d]) * (x[d] - xc[d]);
  return d2;
}

//! geometry of the domain, needed by some problems
struct DomainInfo
{
  real_t xmin[3] = { 0, 0, 0 };
  real_t length[3] = { 1, 1, 1 };
  real_t cell_size = 1; //!< smallest cell size (unused by default)
};

//! Gresho vortex (canoP-legacy ic_*_gresho): azimuthal velocity and pressure at radius r
KOKKOS_INLINE_FUNCTION void
gresho_profile(real_t r, real_t P0, real_t & utheta, real_t & pressure)
{
  if (r < 0.2)
  {
    utheta = 5. * r;
    pressure = P0 + 5. * 5. * r * r / 2.;
  }
  else if (r < 0.4)
  {
    utheta = 2. - 5. * r;
    pressure = P0 + 5. * 5. * r * r / 2. + 4. * (1. - 5. * r + Kokkos::log(5. * r));
  }
  else
  {
    utheta = 0.;
    pressure = P0 - 2. + Kokkos::log(4. * 4.);
  }
}

/**
 * Velocity perturbation of the Rayleigh-Taylor instability along x (canoP-legacy
 * ic_*_rayleigh_taylor): random (hash of the coordinates) or a Gaussian of width `width` around
 * the interface x0, modulated by cos(2 pi mode y / Ly) cos(2 pi mode z / Lz).
 */
template <size_t dim>
KOKKOS_INLINE_FUNCTION real_t
rayleigh_taylor_velocity(XYZ<dim> const &   x,
                         real_t             x0,
                         real_t             amplitude,
                         real_t             mode,
                         real_t             width,
                         int                random,
                         int                seed,
                         DomainInfo const & dom)
{
  if (random)
  {
    const auto ix = static_cast<uint64_t>(1e6 * x[IX] + 1e9);
    const auto iy = static_cast<uint64_t>(1e6 * x[IY] + 1e9);
    uint64_t   iz = 0;
    if constexpr (dim == 3)
      iz = static_cast<uint64_t>(1e6 * x[IZ] + 1e9);
    return amplitude * (hash_uniform(ix, iy, iz, seed) - 0.5);
  }
  real_t z = 0;
  if constexpr (dim == 3)
    z = x[IZ];
  return amplitude * Kokkos::cos(mode * 2 * M_PI * x[IY] / dom.length[IY]) *
         Kokkos::cos(mode * 2 * M_PI * z / dom.length[IZ]) *
         Kokkos::exp(-(x[IX] - x0) * (x[IX] - x0) / 2 / width / width);
}

//! placeholder of a problem that a model does not have
template <size_t dim, typename Model>
struct Unavailable
{
  static constexpr bool available = false;
  struct Params
  {};

  static Params
  read(Settings const &, DomainInfo const &)
  {
    return {};
  }

  KOKKOS_INLINE_FUNCTION static typename Model::Prim
  initial_state(XYZ<dim> const &, Params const &)
  {
    typename Model::Prim q;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      q[ivar] = 0;
    return q;
  }
};

} // namespace canop

#endif // CANOP_INIT_PROBLEMS_COMMON_H_
