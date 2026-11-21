// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Fields.h
 * \brief Output fields (canoP-legacy quad_get_field): the variables of the registry of the model
 *        (models/Variables.h) requested in io.write_variables.
 */
#ifndef CANOP_IO_FIELDS_H_
#define CANOP_IO_FIELDS_H_

#include <models/Variables.h>
#include <scheme/KernelUtils.h>

namespace canop
{

//! the requested fields of the owned blocks, from the conservative (U) and primitive (Q) states
template <size_t dim, typename Model, typename device_t>
struct FieldsFunctor
{
  using T = KernelTypes<dim, device_t>;
  typename T::DataArrayBlock_t       U, Q, out;
  Kokkos::View<FieldRef *, device_t> ids;
  typename Model::Params             mp;

  static void
  apply(typename T::DataArrayBlock_t       U,
        typename T::DataArrayBlock_t       Q,
        typename T::DataArrayBlock_t       out,
        Kokkos::View<FieldRef *, device_t> ids,
        int32_t                            num_owned,
        typename Model::Params const &     mp)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>(
      "canop::Fields", 0, num_owned, to_icoord<dim>(U.block_size()), zero, FieldsFunctor{ U, Q, out, ids, mp });
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    const auto u = load<typename Model::Cons>(U, c, iOct);
    const auto q = load<typename Model::Prim>(Q, c, iOct);
    for (size_t k = 0; k < ids.extent(0); ++k)
      at<dim>(out, c, int(k), iOct) = field_value<Model>(ids(k), u, q, mp);
  }
};

} // namespace canop

#endif // CANOP_IO_FIELDS_H_
