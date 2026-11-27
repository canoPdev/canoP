// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file KernelUtils.h
 * \brief Types and helpers shared by the finite volume kernels on block AMR data.
 */
#ifndef CANOP_SCHEME_KERNEL_UTILS_H_
#define CANOP_SCHEME_KERNEL_UTILS_H_

#include <string>

#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // DataArrayBlock
#include <kalypsso/core/DataArrayGhostedBlock.h>
#include <kalypsso/core/orchard_key_base.h>
#include <kalypsso/core/orchard_key_utils.h>
#include <kalypsso/core/amr_hashmap.h>
#include <kalypsso/core/ConformalFaceStatus.h>
#include <kalypsso/core/StencilHelper.h>
#include <kalypsso/core/AMRContext.h>

#include <scheme/SchemeOptions.h>

namespace canop
{

//! Integer coordinates of a cell in a block.
template <size_t dim>
using ICoord = Kokkos::Array<int32_t, dim>;

//! Coordinates of a linear index in a box of sizes n (x fastest).
template <size_t dim, typename S>
KOKKOS_INLINE_FUNCTION ICoord<dim>
unravel(int32_t index, S const & n)
{
  ICoord<dim> c;
  c[IX] = index % n[IX];
  index /= n[IX];
  c[IY] = index % n[IY];
  if constexpr (dim == 3)
    c[IZ] = index / n[IY];
  return c;
}

//! Variable ivar of cell c of octant iOct in a block array, in 2D or 3D.
template <size_t dim, typename A>
KOKKOS_INLINE_FUNCTION real_t &
at(A const & a, ICoord<dim> const & c, int ivar, int32_t iOct)
{
  if constexpr (dim == 2)
    return a(c[IX], c[IY], ivar, iOct);
  else
    return a(c[IX], c[IY], c[IZ], ivar, iOct);
}

//! c shifted by s cells along dir.
template <size_t dim>
KOKKOS_INLINE_FUNCTION ICoord<dim>
shifted(ICoord<dim> c, int dir, int s)
{
  c[dir] += s;
  return c;
}

//! Kokkos and kalypsso-core types of the kernels.
template <size_t dim, typename device_t>
struct KernelTypes
{
  using exec_space = typename device_t::execution_space;
  using DataArrayBlock_t = kalypsso::DataArrayBlock<dim, real_t, device_t>;
  using DataArrayGhostedBlock_t = kalypsso::DataArrayGhostedBlock<dim, real_t, device_t>;
  using orchard_key_view_t = typename kalypsso::orchard_key_base_t<device_t>::view_t;
  using amr_hashmap_t = typename kalypsso::hashmap_base_t<device_t>::map_t;
  using StencilHelper_t = kalypsso::StencilHelper<dim, device_t>;
  using conformal_status_view_type = kalypsso::conformal_status_view_t<dim, device_t>;
  using amrflags_view_t = typename kalypsso::AMRContext<dim, device_t>::amrflags_view_t;
};

//! ICoord from a size or shift of kalypsso-core.
template <size_t dim, typename S>
KOKKOS_INLINE_FUNCTION ICoord<dim>
to_icoord(S const & s)
{
  ICoord<dim> c;
  for (size_t d = 0; d < dim; ++d)
    c[d] = s[d];
  return c;
}

//! Number of cells of a box of sizes n.
template <size_t dim>
KOKKOS_INLINE_FUNCTION int32_t
num_cells(ICoord<dim> const & n)
{
  int32_t c = 1;
  for (size_t d = 0; d < dim; ++d)
    c *= n[d];
  return c;
}

/**
 * \brief Parallel loop over the cells of the blocks first to first + nblocks - 1.
 *
 * Calls f(iOct, c) for every cell c of the box of sizes n that starts at shift (shift = -g for g
 * ghost layers). The parallel policy of every cell kernel is defined here: a flat range over the
 * cells of all the blocks, or one team per block when canoP is configured with the CMake option
 * `CANOP_BLOCK_TEAM_POLICY`.
 */
template <size_t dim, typename exec_space, typename F>
void
for_each_cell(std::string const & name,
              int32_t             first,
              int32_t             nblocks,
              ICoord<dim> const & n,
              ICoord<dim> const & shift,
              F const &           f)
{
  const int32_t ncells = num_cells<dim>(n);
  if (nblocks <= 0 or ncells <= 0)
    return;
#ifdef CANOP_BLOCK_TEAM_POLICY
  using policy_t = Kokkos::TeamPolicy<exec_space>;
  Kokkos::parallel_for(
    name, policy_t(nblocks, Kokkos::AUTO), KOKKOS_LAMBDA(typename policy_t::member_type const & team) {
      const int32_t iOct = first + team.league_rank();
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ncells), [&](int32_t ic) {
        auto c = unravel<dim>(ic, n);
        for (size_t d = 0; d < dim; ++d)
          c[d] += shift[d];
        f(iOct, c);
      });
    });
#else
  Kokkos::parallel_for(
    name, Kokkos::RangePolicy<exec_space>(first * ncells, (first + nblocks) * ncells), KOKKOS_LAMBDA(int32_t index) {
      const int32_t iOct = index / ncells;
      auto          c = unravel<dim>(index - iOct * ncells, n);
      for (size_t d = 0; d < dim; ++d)
        c[d] += shift[d];
      f(iOct, c);
    });
#endif
}

//! Cell length of octant iOct (blocks of bx cells per direction).
template <size_t dim, typename keys_t>
KOKKOS_INLINE_FUNCTION real_t
cell_length(keys_t const & keys, int32_t iOct, int bx, real_t scaling_factor)
{
  const auto level = kalypsso::orchard_key_t<dim>::level(keys(iOct));
  return kalypsso::compute_cell_length<dim>(level, bx) * scaling_factor;
}

} // namespace canop

#endif // CANOP_SCHEME_KERNEL_UTILS_H_
