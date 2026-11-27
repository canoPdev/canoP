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
 * \brief Update of the owned cells, direction by direction: U += FR(lower face) - FL(upper face),
 *        the fluxes being multiplied by dt/dx.
 *
 * At a coarse/fine face the coarse cell uses the fluxes of the fine sub-faces computed by the fine
 * cells (on the coarse side: FR at their upper faces, FL at their lower faces), so the parts of FL
 * and FR common to both sides (all the conservative variables) are exchanged conservatively.
 *
 * The variables are updated one after the other, without a local copy of the state of the cell:
 * their number is known at run time only, and an array indexed by it would be in the local memory
 * of the thread on a GPU (read and written for every cell).
 */
template <size_t dim, typename device_t>
struct UpdateFunctor
{
  using T = KernelTypes<dim, device_t>;

  typename T::StencilHelper_t            stencil;          //!< neighbors across the octants
  typename T::orchard_key_view_t         keys;             //!< keys of the local octants
  typename T::conformal_status_view_type conformal_status; //!< level of the neighbor of each face
  typename T::DataArrayBlock_t           Uout;             //!< state, Uin on entry
  //! Left and right fluxes of each direction (FluxesR = FluxesL for a conservative model).
  typename T::DataArrayBlock_t FluxesL[3], FluxesR[3];
  ICoord<dim>                  bsize; //!< cells per block in each direction
  int                          nvar;  //!< number of conservative variables

  //! Update the owned octants 0 to num_owned - 1.
  static void
  apply(UpdateFunctor const & f, int32_t num_owned)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::Update", 0, num_owned, f.bsize, zero, f);
  }

  //! The neighbor octant across the face (dir, side) of octant iOct is finer.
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

  //! The finer neighbor cell across the face (dir, side) of cell c.
  KOKKOS_INLINE_FUNCTION kalypsso::CellLocation<dim>
  finer_neighbor(int32_t iOct, ICoord<dim> const & c, int dir, int side) const
  {
    kalypsso::shift_t<dim> shift;
    for (size_t d = 0; d < dim; ++d)
      shift[d] = 0;
    shift[dir] = side;
    kalypsso::coord_t<dim> coords;
    for (size_t d = 0; d < dim; ++d)
      coords[d] = c[d];
    const kalypsso::CellLocation<dim> loc{ coords, keys(iOct), iOct, false };
    return stencil.getNeighLocFinerNearer(loc, shift);
  }

  /**
   * \brief Flux of a coarse face from the fluxes of its fine sub-faces, as seen by the coarse cell.
   *
   * For a finer neighbor below (side < 0) the coarse cell is on the right of the sub-faces (FR at
   * the upper faces of the fine cells), above it is on their left (FL at their lower faces). The
   * sum over the \f$ 2^{dim-1} \f$ sub-faces is divided by \f$ 2^{dim} \f$: their mean flux,
   * rescaled by 1/2 from the factor dt/dx of the fine cells to that of the coarse cell.
   */
  KOKKOS_INLINE_FUNCTION real_t
  fine_flux(kalypsso::CellLocation<dim> const & neigh, int dir, int side, int ivar) const
  {
    constexpr real_t volume_ratio = 1 << dim;
    auto const &     fluxes = side < 0 ? FluxesR[dir] : FluxesL[dir];
    return stencil.compute_face_siblings_sum(neigh, ivar, fluxes, side < 0) / volume_ratio;
  }

  //! Update of cell c of octant iOct.
  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    // faces at a finer neighbor (block borders only): location of the fine cells, once per face
    bool                        finer[dim][2];
    kalypsso::CellLocation<dim> neigh[dim][2];
    for (size_t dir = 0; dir < dim; ++dir)
    {
      finer[dir][0] = c[dir] == 0 and neighbor_is_finer(iOct, dir, -1);
      finer[dir][1] = c[dir] == bsize[dir] - 1 and neighbor_is_finer(iOct, dir, +1);
      if (finer[dir][0])
        neigh[dir][0] = finer_neighbor(iOct, c, dir, -1);
      if (finer[dir][1])
        neigh[dir][1] = finer_neighbor(iOct, c, dir, +1);
    }

    for (int ivar = 0; ivar < nvar; ++ivar)
    {
      real_t u = at<dim>(Uout, c, ivar, iOct);
      for (size_t dir = 0; dir < dim; ++dir)
      {
        // lower face: the cell is on the right of the face
        const real_t Flower =
          finer[dir][0] ? fine_flux(neigh[dir][0], dir, -1, ivar) : at<dim>(FluxesR[dir], c, ivar, iOct);
        // upper face: the cell is on the left of the face
        const real_t Fupper = finer[dir][1] ? fine_flux(neigh[dir][1], dir, +1, ivar)
                                            : at<dim>(FluxesL[dir], shifted<dim>(c, dir, +1), ivar, iOct);
        u += Flower - Fupper;
      }
      at<dim>(Uout, c, ivar, iOct) = u;
    }
  }
};

} // namespace canop

#endif // CANOP_SCHEME_UPDATE_H_
