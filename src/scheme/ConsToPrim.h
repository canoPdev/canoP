// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file ConsToPrim.h
 * \brief Primitive variables of the blocks.
 */
#ifndef CANOP_SCHEME_CONS_TO_PRIM_H_
#define CANOP_SCHEME_CONS_TO_PRIM_H_

#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Primitive variables of the blocks of A (ghosted blocks, ghost cells included, or blocks without
 * ghost cells).
 */
template <size_t dim, typename Model, typename device_t, typename A = typename KernelTypes<dim, device_t>::DataArrayGhostedBlock_t>
struct ConsToPrimFunctor
{
  using T = KernelTypes<dim, device_t>;
  A                      Ug, Qg;
  typename Model::Params params;

  //! on the num_octants ghosted blocks, ghost cells included
  static void
  apply(typename T::DataArrayGhostedBlock_t Ug,
        typename T::DataArrayGhostedBlock_t Qg,
        int32_t                             num_octants,
        typename Model::Params const &      params)
  {
    for_each_cell<dim, typename T::exec_space>("canop::ConsToPrim",
                                               0,
                                               num_octants,
                                               to_icoord<dim>(Ug.ghosted_block_size()),
                                               to_icoord<dim>(Ug.shift()),
                                               ConsToPrimFunctor{ Ug, Qg, params });
  }

  //! on the num_octants blocks without ghost cells
  static void
  apply_blocks(typename T::DataArrayBlock_t   U,
               typename T::DataArrayBlock_t   Q,
               int32_t                        num_octants,
               typename Model::Params const & params)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::ConsToPrimBlocks",
                                               0,
                                               num_octants,
                                               to_icoord<dim>(U.block_size()),
                                               zero,
                                               ConsToPrimFunctor<dim, Model, device_t, typename T::DataArrayBlock_t>{ U, Q, params });
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    typename Model::Prim q;
    Model::cons_to_prim(load<typename Model::Cons>(Ug, c, iOct), q, params);
    store(Qg, c, iOct, q);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_CONS_TO_PRIM_H_
