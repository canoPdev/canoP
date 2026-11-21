// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Fluxes.h
 * \brief Left and right fluxes of the faces of one direction.
 */
#ifndef CANOP_SCHEME_FLUXES_H_
#define CANOP_SCHEME_FLUXES_H_

#include <models/Variables.h>
#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Fluxes of the faces of one direction, stored multiplied by dt/dx. As in canoP-legacy each face
 * has a left flux FL, applied to the cell on its left, and a right flux FR, applied to the cell
 * on its right; they differ by the non-conservative products, which depend on the state of each
 * cell (FL = FR for a conservative model, then only FL is stored).
 *
 * The face states are the cell states (space_order = 1) or their MUSCL reconstruction
 * (space_order = 2) with the limited slopes. This kernel does not know the boundaries: the faces of
 * the domain are recomputed by WallFluxesFunctor with the ghost states of the boundary conditions.
 */
template <size_t dim, typename Model, typename device_t>
struct FluxesFunctor
{
  using T = KernelTypes<dim, device_t>;
  using Cons = typename Model::Cons;
  using Prim = typename Model::Prim;

  typename T::orchard_key_view_t      keys;
  typename T::DataArrayGhostedBlock_t Ug;    //!< conservative state of the cells
  typename T::DataArrayGhostedBlock_t Qg;    //!< primitive state of the cells
  typename T::DataArrayGhostedBlock_t S[3];  //!< slopes
  //! flux applied to the cell on the left of the face (FL) and on the right (FR); for a
  //! conservative model FluxesR is FluxesL and is not written
  typename T::DataArrayBlock_t FluxesL, FluxesR;
  typename Model::Params       params;
  SchemeOptions                opt;
  int                          dir;
  real_t                       dt, scaling_factor;
  int                          bx;

  //! faces of the blocks 0 .. num_octants - 1
  void
  apply(int32_t num_octants) const
  {
    auto n = to_icoord<dim>(Ug.block_size());
    n[dir]++;
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::Fluxes", 0, num_octants, n, zero, *this);
  }

  //! primitive state of cell c at its face in direction dir, side s (+1: upper, -1: lower)
  KOKKOS_INLINE_FUNCTION Prim
  face_state(ICoord<dim> const & c, int32_t iOct, int s) const
  {
    Prim q = load<Prim>(Qg, c, iOct);
    if (opt.space_order == 2)
      for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
        q[ivar] += 0.5 * s * at<dim>(S[dir], c, ivar, iOct);
    return q;
  }

  //! gradients of the primitive variables of cell c (per unit length, not rotated)
  KOKKOS_INLINE_FUNCTION void
  gradients(ICoord<dim> const & c, int32_t iOct, real_t dx, Prim g[dim]) const
  {
    for (size_t d = 0; d < dim; ++d)
      for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
        g[d][ivar] = at<dim>(S[d], c, ivar, iOct) / dx;
  }

  //! rotate the gradients so that dir is IX
  KOKKOS_INLINE_FUNCTION void
  rotate_gradients(Prim g[dim]) const
  {
    for (size_t d = 0; d < dim; ++d)
      rotate_prim<Model>(g[d], dir);
    const Prim tmp = g[IX];
    g[IX] = g[dir];
    g[dir] = tmp;
  }

  /**
   * Fluxes of the face between the cells cL and cR = cL + 1 from its face states and the
   * gradients of the two cells (not rotated; the gradients are used by the diffusion fluxes
   * only).
   */
  KOKKOS_INLINE_FUNCTION void
  store_fluxes(int32_t             iOct,
               ICoord<dim> const & cR,
               real_t              dx,
               Prim                qL,
               Prim                qR,
               Prim                gL[dim],
               Prim                gR[dim]) const
  {
    const auto cL = shifted<dim>(cR, dir, -1);
    rotate_prim<Model>(qL, dir);
    rotate_prim<Model>(qR, dir);

    // states of the left and right cells, for the non-conservative products
    Cons uL = load<Cons>(Ug, cL, iOct);
    Cons uR = load<Cons>(Ug, cR, iOct);
    rotate_cons<Model>(uL, dir);
    rotate_cons<Model>(uR, dir);

    Cons FL, FR, F;
    for (int ivar = 0; ivar < Model::NCONS; ++ivar)
    {
      FL[ivar] = 0;
      FR[ivar] = 0;
      F[ivar] = 0;
    }

    Model::riemann(opt.hyperbolic, qL, qR, uL, uR, params, FL, FR);

    // diffusion fluxes, the same for the two cells
    if (opt.has_diffusion())
    {
      rotate_gradients(gL);
      rotate_gradients(gR);
      // same order as canoP-legacy update_flux: conductivity, then viscosity
      Model::diffusion(opt.conductivity, qL, qR, gL, gR, params, F);
      Model::diffusion(opt.viscosity, qL, qR, gL, gR, params, F);
      for (int ivar = 0; ivar < Model::NCONS; ++ivar)
      {
        FL[ivar] += F[ivar];
        FR[ivar] += F[ivar];
      }
    }

    rotate_cons<Model>(FL, dir);
    const real_t dtdx = dt / dx;
    for (int ivar = 0; ivar < Model::NCONS; ++ivar)
      at<dim>(FluxesL, cR, ivar, iOct) = FL[ivar] * dtdx;
    if constexpr (Model::HAS_NONCONSERVATIVE)
    {
      rotate_cons<Model>(FR, dir);
      for (int ivar = 0; ivar < Model::NCONS; ++ivar)
        at<dim>(FluxesR, cR, ivar, iOct) = FR[ivar] * dtdx;
    }
  }

  //! face between the cells cR - 1 and cR (cR in the box of the faces of the block)
  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & cR) const
  {
    const auto   cL = shifted<dim>(cR, dir, -1);
    const real_t dx = cell_length<dim>(keys, iOct, bx, scaling_factor);
    Prim         gL[dim], gR[dim];
    if (opt.has_diffusion())
    {
      gradients(cL, iOct, dx, gL);
      gradients(cR, iOct, dx, gR);
    }
    store_fluxes(iOct, cR, dx, face_state(cL, iOct, +1), face_state(cR, iOct, -1), gL, gR);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_FLUXES_H_
