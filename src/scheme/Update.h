// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Update.h
 * \brief Finite volume update of the cells with the fluxes of every direction.
 */
#ifndef CANOP_SCHEME_UPDATE_H_
#define CANOP_SCHEME_UPDATE_H_

#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Update of a cell, direction by direction: U += FR(lower face) - FL(upper face). At a
 * coarse/fine face the coarse cell uses the mean of the fluxes of the fine sub-faces computed by
 * the fine cells (on the coarse side: FR at their upper faces, FL at their lower faces), so the
 * parts of FL and FR common to both sides (all the conservative variables) are exchanged
 * conservatively.
 */
template <size_t dim, typename device_t>
struct UpdateFunctor
{
  using T = KernelTypes<dim, device_t>;

  typename T::StencilHelper_t            stencil;
  typename T::orchard_key_view_t         keys;
  typename T::conformal_status_view_type conformal_status;
  typename T::DataArrayBlock_t           Uout;
  //! left and right fluxes of each direction (FluxesR = FluxesL for a conservative model)
  typename T::DataArrayBlock_t FluxesL[3], FluxesR[3];
  ICoord<dim>                  bsize;
  int                          nvar; //!< number of conservative variables

  static void
  apply(UpdateFunctor const & f, int32_t num_owned)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::Update", 0, num_owned, f.bsize, zero, f);
  }

  KOKKOS_INLINE_FUNCTION bool
  neighbor_is_finer(int32_t iOct, int dir, int side) const
  {
    using cfs = kalypsso::conformal_face_status_t<dim>;
    const auto st = conformal_status(iOct);
    uint8_t    s;
    if (dir == IX)
      s = side < 0 ? cfs::face_xmin(st) : cfs::face_xmax(st);
    else if (dir == IY)
      s = side < 0 ? cfs::face_ymin(st) : cfs::face_ymax(st);
    else
    {
      if constexpr (dim == 3)
        s = side < 0 ? cfs::face_zmin(st) : cfs::face_zmax(st);
      else
        return false;
    }
    return s == kalypsso::conformal_neighbor_status::NEIGHBOR_IS_FINER;
  }

  /**
   * Mean of the fluxes of the finer neighbor sub-faces seen by the current (coarse) cell: for a
   * finer neighbor below (side < 0) the coarse cell is on the right of the sub-faces (FR at the
   * upper faces of the fine cells), above it is on their left (FL at their lower faces).
   */
  KOKKOS_INLINE_FUNCTION void
  fine_flux(int32_t iOct, ICoord<dim> const & c, int dir, int side, State & F) const
  {
    constexpr real_t       volume_ratio = 1 << dim;
    kalypsso::shift_t<dim> shift;
    for (size_t d = 0; d < dim; ++d)
      shift[d] = 0;
    shift[dir] = side;
    kalypsso::coord_t<dim> coords;
    for (size_t d = 0; d < dim; ++d)
      coords[d] = c[d];
    const kalypsso::CellLocation<dim> loc{ coords, keys(iOct), iOct, false };
    const auto                        neigh = stencil.getNeighLocFinerNearer(loc, shift);
    const bool                        use_upper_faces = side < 0;
    auto const &                      fluxes = side < 0 ? FluxesR[dir] : FluxesL[dir];
    for (int ivar = 0; ivar < nvar; ++ivar)
      F[ivar] = stencil.compute_face_siblings_sum(neigh, ivar, fluxes, use_upper_faces) / volume_ratio;
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    State u = load<dim>(Uout, c, iOct, nvar);
    for (size_t dir = 0; dir < dim; ++dir)
    {
      // lower face: the cell is on the right of the face
      State Flower;
      if (c[dir] == 0 and neighbor_is_finer(iOct, dir, -1))
        fine_flux(iOct, c, dir, -1, Flower);
      else
        Flower = load<dim>(FluxesR[dir], c, iOct, nvar);

      // upper face: the cell is on the left of the face
      State Fupper;
      if (c[dir] == bsize[dir] - 1 and neighbor_is_finer(iOct, dir, +1))
        fine_flux(iOct, c, dir, +1, Fupper);
      else
        Fupper = load<dim>(FluxesL[dir], shifted<dim>(c, dir, +1), iOct, nvar);

      for (int ivar = 0; ivar < nvar; ++ivar)
        u[ivar] += Flower[ivar] - Fupper[ivar];
    }
    store<dim>(Uout, c, iOct, u, nvar);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_UPDATE_H_
