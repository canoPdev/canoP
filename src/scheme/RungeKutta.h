// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file RungeKutta.h
 * \brief Last step of the Runge-Kutta scheme of order 2 (SSP, Heun), after its two stages
 *        U1 = U^n + dt L(U^n) and U2 = U1 + dt L(U1): U^{n+1} = (U^n + U2) / 2.
 */
#ifndef CANOP_SCHEME_RUNGE_KUTTA_H_
#define CANOP_SCHEME_RUNGE_KUTTA_H_

#include <scheme/KernelUtils.h>

namespace canop
{

template <size_t dim, typename Model, typename device_t>
struct RungeKutta2Functor
{
  using T = KernelTypes<dim, device_t>;
  using Cons = typename Model::Cons;

  typename T::DataArrayBlock_t Un; //!< state at t^n
  typename T::DataArrayBlock_t U2; //!< state after the second stage, replaced by U^{n+1}

  //! U2 = (Un + U2) / 2 on the owned cells
  static void
  apply(typename T::DataArrayBlock_t Un, typename T::DataArrayBlock_t U2, int32_t num_owned)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>(
      "canop::RungeKutta2", 0, num_owned, to_icoord<dim>(Un.block_size()), zero, RungeKutta2Functor{ Un, U2 });
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    const Cons un = load<Cons>(Un, c, iOct);
    Cons       u = load<Cons>(U2, c, iOct);
    for (int ivar = 0; ivar < Model::NCONS; ++ivar)
      u[ivar] = 0.5 * (un[ivar] + u[ivar]);
    store(U2, c, iOct, u);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_RUNGE_KUTTA_H_
