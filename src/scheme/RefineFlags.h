// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file RefineFlags.h
 * \brief Refinement flags of the blocks (canoP-legacy iterator_mark_adapt).
 */
#ifndef CANOP_SCHEME_REFINE_FLAGS_H_
#define CANOP_SCHEME_REFINE_FLAGS_H_

#include <models/Variables.h>
#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Refinement indicator of a block: max over its cells and their face neighbors of the indicator
 * of the selected refinement condition (relative jump of conservative variables); the block is
 * refined above epsilon_refine and coarsened below epsilon_coarsen. One team per block, the cells
 * of the block are reduced by the threads of the team.
 */
template <size_t dim, typename Model, typename device_t>
struct RefineFlagsFunctor
{
  using T = KernelTypes<dim, device_t>;
  using policy_t = Kokkos::TeamPolicy<typename T::exec_space>;
  using member_t = typename policy_t::member_type;

  typename T::orchard_key_view_t      keys;
  typename T::DataArrayGhostedBlock_t Ug, Qg; //!< Qg: only for the criteria on primitive variables
  typename T::amrflags_view_t         flags;
  RefineCriterion                     criterion;
  typename Model::Params              params;
  int                                 level_min, level_max;
  real_t                              eps_refine, eps_coarsen;
  ICoord<dim>                         bsize;
  int32_t                             ncells;

  static void
  apply(typename T::orchard_key_view_t      keys,
        typename T::DataArrayGhostedBlock_t Ug,
        typename T::DataArrayGhostedBlock_t Qg,
        typename T::amrflags_view_t         flags,
        int32_t                             num_owned,
        RefineCriterion const &             criterion,
        typename Model::Params const &      params,
        int                                 level_min,
        int                                 level_max,
        real_t                              eps_refine,
        real_t                              eps_coarsen)
  {
    if (num_owned <= 0)
      return;
    const auto         bs = to_icoord<dim>(Ug.block_size());
    RefineFlagsFunctor f{
      keys, Ug, Qg, flags, criterion, params, level_min, level_max, eps_refine, eps_coarsen, bs, num_cells<dim>(bs)
    };
    Kokkos::parallel_for("canop::RefineFlags", policy_t(num_owned, Kokkos::AUTO), f);
  }

  //! max of the indicator between cell c and its face neighbors
  KOKKOS_INLINE_FUNCTION real_t
  cell_indicator(int32_t iOct, ICoord<dim> const & c) const
  {
    using Cons = typename Model::Cons;
    using Prim = typename Model::Prim;
    const bool prim = criterion.needs_primitive();
    real_t     eps = -1.0;
    const Cons a = load<Cons>(Ug, c, iOct);
    Prim       qa, qb;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      qa[ivar] = qb[ivar] = 0;
    if (prim)
      qa = load<Prim>(Qg, c, iOct);
    for (size_t dir = 0; dir < dim; ++dir)
      for (int s = -1; s <= 1; s += 2)
      {
        const auto cn = shifted<dim>(c, dir, s);
        if (prim)
          qb = load<Prim>(Qg, cn, iOct);
        eps = Kokkos::fmax(eps, refine_indicator<Model>(criterion, a, qa, load<Cons>(Ug, cn, iOct), qb, params));
      }
    return eps;
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(member_t const & team) const
  {
    const int32_t iOct = team.league_rank();
    real_t        eps_max = -1.0;
    Kokkos::parallel_reduce(
      Kokkos::TeamThreadRange(team, ncells),
      [&](int32_t ic, real_t & m) { m = Kokkos::fmax(m, cell_indicator(iOct, unravel<dim>(ic, bsize))); },
      Kokkos::Max<real_t>(eps_max));
    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      const int level = kalypsso::orchard_key_t<dim>::level(keys(iOct));
      auto      flag = kalypsso::AMRContextBase::KALYPSSO_DO_NOTHING;
      if (level > level_min and eps_max < eps_coarsen)
        flag = kalypsso::AMRContextBase::KALYPSSO_DO_COARSEN;
      else if (level < level_max and eps_max > eps_refine)
        flag = kalypsso::AMRContextBase::KALYPSSO_DO_REFINE;
      flags(iOct) = flag;
    });
  }
};

} // namespace canop

#endif // CANOP_SCHEME_REFINE_FLAGS_H_
