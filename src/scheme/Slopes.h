// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Slopes.h
 * \brief Limited slopes of the primitive variables (MUSCL reconstruction).
 */
#ifndef CANOP_SCHEME_SLOPES_H_
#define CANOP_SCHEME_SLOPES_H_

#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * \brief Limited differences of the primitive variables in each direction, on the blocks and
 *        their first ghost layer.
 *
 * These are the MUSCL slopes (`space_order = 2`), zero at first order. The diffusion fluxes do
 * not use them: they compute unlimited gradients at the faces (`face_gradient` in
 * `physics/loops.py`).
 */
template <size_t dim, typename device_t>
struct SlopesFunctor
{
  using T = KernelTypes<dim, device_t>;
  typename T::DataArrayGhostedBlock_t Qg;      //!< primitive variables, 2 ghost layers
  typename T::DataArrayGhostedBlock_t S[3];    //!< slopes along x, y, z, 1 ghost layer
  Limiter                             limiter; //!< scalar limiter
  bool                                enabled; //!< false at first order: zero slopes
  int                                 nvar;    //!< number of primitive variables

  //! Slopes of the octants 0 to num_octants - 1.
  static void
  apply(typename T::DataArrayGhostedBlock_t Qg,
        typename T::DataArrayGhostedBlock_t Sx,
        typename T::DataArrayGhostedBlock_t Sy,
        typename T::DataArrayGhostedBlock_t Sz,
        int32_t                             num_octants,
        Limiter                             limiter,
        bool                                enabled)
  {
    for_each_cell<dim, typename T::exec_space>("canop::Slopes",
                                               0,
                                               num_octants,
                                               to_icoord<dim>(Sx.ghosted_block_size()),
                                               to_icoord<dim>(Sx.shift()),
                                               SlopesFunctor{ Qg, { Sx, Sy, Sz }, limiter, enabled, static_cast<int>(Qg.num_vars()) });
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    for (size_t dir = 0; dir < dim; ++dir)
    {
      const auto cm = shifted<dim>(c, dir, -1);
      const auto cp = shifted<dim>(c, dir, +1);
      for (int ivar = 0; ivar < nvar; ++ivar)
      {
        real_t s = 0;
        if (enabled)
        {
          const real_t q = at<dim>(Qg, c, ivar, iOct);
          s = limiter::apply(limiter, q - at<dim>(Qg, cm, ivar, iOct), at<dim>(Qg, cp, ivar, iOct) - q);
        }
        at<dim>(S[dir], c, ivar, iOct) = s;
      }
    }
  }
};

} // namespace canop

#endif // CANOP_SCHEME_SLOPES_H_
