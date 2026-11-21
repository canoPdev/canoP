// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Sources.h
 * \brief Source terms: rate sources in the stages, instantaneous relaxations after the time step.
 */
#ifndef CANOP_SCHEME_SOURCES_H_
#define CANOP_SCHEME_SOURCES_H_

#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Source terms of one kind, in the order of the slots of SchemeOptions (gravity, pressure
 * relaxation, velocity relaxation):
 * - the rate sources S(U) (gravity), in each stage of the time integration:
 *   Unew += dt S(Uold), Uold being the state at the beginning of the stage, Unew the stage
 *   updated by the fluxes;
 * - the instantaneous relaxations (7 equations model), projections on the equilibrium applied to
 *   Unew at the end of the time step (they use Unew only).
 */
template <size_t dim, typename Model, typename device_t>
struct SourcesFunctor
{
  using T = KernelTypes<dim, device_t>;
  typename T::DataArrayBlock_t Uold, Unew;
  typename Model::Params       params;
  SchemeOptions                opt;
  real_t                       dt;
  bool                         relaxations; //!< the relaxations, or the rate sources

  static void
  apply(typename T::DataArrayBlock_t   Uold,
        typename T::DataArrayBlock_t   Unew,
        int32_t                        num_owned,
        real_t                         dt,
        typename Model::Params const & params,
        SchemeOptions const &          opt,
        bool                           relaxations)
  {
    bool any = false;
    for (int i = 0; i < NUM_SOURCE_SLOTS; ++i)
      any = any or (opt.sources[i] != SourceTerm::NONE and is_relaxation(opt.sources[i]) == relaxations);
    if (not any)
      return;
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>(relaxations ? "canop::Relaxations" : "canop::Sources",
                                               0,
                                               num_owned,
                                               to_icoord<dim>(Uold.block_size()),
                                               zero,
                                               SourcesFunctor{ Uold, Unew, params, opt, dt, relaxations });
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    using Cons = typename Model::Cons;
    typename Model::Prim q, qn;
    Cons                 w = load<Cons>(Unew, c, iOct);
    Model::cons_to_prim(load<Cons>(Uold, c, iOct), q, params);
    Model::cons_to_prim(w, qn, params);
    for (int i = 0; i < NUM_SOURCE_SLOTS; ++i)
    {
      if (opt.sources[i] == SourceTerm::NONE or is_relaxation(opt.sources[i]) != relaxations)
        continue;
      Model::source(opt.sources[i], q, qn, w, dt, params);
      Model::cons_to_prim(w, qn, params);
    }
    store(Unew, c, iOct, w);
  }
};

} // namespace canop

#endif // CANOP_SCHEME_SOURCES_H_
