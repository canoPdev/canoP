// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file WallFluxes.h
 * \brief Fluxes of the faces of the domain boundary.
 */
#ifndef CANOP_SCHEME_WALL_FLUXES_H_
#define CANOP_SCHEME_WALL_FLUXES_H_

#include <scheme/Fluxes.h>

namespace canop
{

/**
 * Recompute the fluxes of the faces of the domain boundary of one direction (computed by
 * FluxesFunctor with the ghost cells as inner cells) with the ghost face state and gradients given
 * by the boundary conditions (Boundaries: see init/BoundaryConditions.h), as the ghost quadrant data
 * of canoP-legacy.
 */
template <size_t dim, typename Model, typename device_t, typename Boundaries>
struct WallFluxesFunctor
{
  using T = KernelTypes<dim, device_t>;
  using Prim = typename Model::Prim;
  using key_t = kalypsso::orchard_key_t<dim>;

  FluxesFunctor<dim, Model, device_t> flux; //!< its cell-centred primitive states Qg, face states
  Boundaries                          bc;
  kalypsso::brick_size_t<dim>         brick_sizes;
  ICoord<dim>                         bsize;

  static void
  apply(FluxesFunctor<dim, Model, device_t> const & flux,
        Boundaries const &                          bc,
        kalypsso::brick_size_t<dim> const &         brick_sizes,
        int32_t                                     num_octants)
  {
    const int dir = flux.dir;
    if (not(bc.has_wall(2 * dir) or bc.has_wall(2 * dir + 1)))
      return;
    WallFluxesFunctor f{ flux, bc, brick_sizes, to_icoord<dim>(flux.Ug.block_size()) };
    // the two faces of the block along dir (lower: 0, upper: 1)
    auto n = f.bsize;
    n[dir] = 2;
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::WallFluxes", 0, num_octants, n, zero, f);
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    const int  dir = flux.dir;
    const bool upper = c[dir] == 1;
    const int  face = 2 * dir + (upper ? 1 : 0);
    if (not bc.has_wall(face) or not key_t::is_at_domain_border(flux.keys(iOct), face, brick_sizes))
      return;

    auto cR = c;
    cR[dir] = upper ? bsize[dir] : 0;
    const auto          cL = shifted<dim>(cR, dir, -1);
    ICoord<dim> const & cin = upper ? cL : cR;
    ICoord<dim> const & cghost = upper ? cR : cL;
    const WallKind      kind = bc.wall_kind(face, flux.keys(iOct), cin);
    if (kind == WallKind::NONE)
      return;

    const real_t dx = cell_length<dim>(flux.keys, iOct, flux.bx, flux.scaling_factor);
    Prim         qL = flux.face_state(cL, iOct, +1);
    Prim         qR = flux.face_state(cR, iOct, -1);
    bc.ghost_face_state(kind, dir, upper ? qL : qR, load<Prim>(flux.Qg, cghost, iOct), upper ? qR : qL);

    Prim gL[dim], gR[dim];
    if (flux.opt.has_diffusion())
    {
      flux.gradients(cL, iOct, dx, gL);
      flux.gradients(cR, iOct, dx, gR);
      bc.ghost_gradients(kind, dir, upper, dx, upper ? gL : gR, load<Prim>(flux.Qg, cin, iOct), upper ? gR : gL);
    }
    flux.store_fluxes(iOct, cR, dx, qL, qR, gL, gR);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_WALL_FLUXES_H_
