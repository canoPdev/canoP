// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file TimeStep.h
 * \brief Inverse of the stable time step (canoP-legacy iterator_time_step).
 */
#ifndef CANOP_SCHEME_TIME_STEP_H_
#define CANOP_SCHEME_TIME_STEP_H_

#include <kalypsso/core/AMRMeshInfo.h>

#include <scheme/KernelUtils.h>

namespace canop
{

/**
 * Max of the inverse of the stable time step of each enabled flux, over the owned cells and the
 * cells outside the domain: the states imposed by the boundary conditions (dirichlet, jet inlet,
 * poiseuille inlet and outlet) enter the domain and limit the time step as the inner states
 * (canoP-legacy: owned cells only, so the first time step of the jet, with a fluid at rest and a
 * fast liquid at the inlet, was 75 times the stable one). The mirrored states of the walls and of
 * the outflow faces have the wave speeds of the inner cells and do not change the time step.
 */
template <size_t dim, typename Model, typename device_t>
struct InvDtFunctor
{
  using T = KernelTypes<dim, device_t>;
  typename T::orchard_key_view_t keys;
  typename T::DataArrayBlock_t   U;
  typename Model::Params         params;
  SchemeOptions                  opt;
  real_t                         scaling_factor;
  int                            bx;

  //! U: state of the owned cells and of the cells outside the domain (boundary conditions applied)
  static real_t
  apply(typename T::orchard_key_view_t keys,
        typename T::DataArrayBlock_t   U,
        kalypsso::AMRMeshInfo const &  info,
        real_t                         scaling_factor,
        typename Model::Params const & params,
        SchemeOptions const &          opt)
  {
    InvDtFunctor f{ keys, U, params, opt, scaling_factor, int(U.block_size()[IX]) };
    const auto   n = to_icoord<dim>(U.block_size());
    const real_t owned =
      max_over_cells<dim, typename T::exec_space>("canop::InvDt", 0, info.local_num_quadrants(), n, f);
    const real_t outside = max_over_cells<dim, typename T::exec_space>(
      "canop::InvDtOutside", info.first_outside_quad_local_id(), info.total_local_number_of_outside_quads(), n, f);
    return Kokkos::fmax(owned, outside);
  }

  KOKKOS_INLINE_FUNCTION real_t
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    typename Model::Prim q;
    Model::cons_to_prim(load<typename Model::Cons>(U, c, iOct), q, params);
    const real_t dx = cell_length<dim>(keys, iOct, bx, scaling_factor);
    real_t       invdt = -1;
    if (opt.hyperbolic != HyperbolicFlux::NONE)
      invdt = Kokkos::fmax(invdt, Model::hydro_invdt(q, dx, params));
    if (opt.conductivity != DiffusionFlux::NONE)
      invdt = Kokkos::fmax(invdt, Model::cond_invdt(q, dx, params));
    if (opt.viscosity != DiffusionFlux::NONE)
      invdt = Kokkos::fmax(invdt, Model::visc_invdt(q, dx, params));
    return invdt;
  }
};

} // namespace canop

#endif // CANOP_SCHEME_TIME_STEP_H_
