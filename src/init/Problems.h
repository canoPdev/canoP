// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Problems.h
 * \brief Initial conditions of each model (and the model specific parameters of the boundary
 *        conditions): MonofluidProblems.h, Bifluid5eqProblems.h, Bifluid7eqProblems.h.
 */
#ifndef CANOP_INIT_PROBLEMS_H_
#define CANOP_INIT_PROBLEMS_H_

#include <init/MonofluidProblems.h>
#include <init/Bifluid5eqProblems.h>
#include <init/Bifluid7eqProblems.h>

namespace canop
{

template <typename Model>
struct ProblemsOf;

template <size_t dim>
struct ProblemsOf<Monofluid<dim>>
{
  using type = MonofluidProblems<dim>;
};

template <size_t dim>
struct ProblemsOf<Bifluid5eq<dim>>
{
  using type = Bifluid5eqProblems<dim>;
};

template <size_t dim>
struct ProblemsOf<Bifluid7eq<dim>>
{
  using type = Bifluid7eqProblems<dim>;
};

} // namespace canop

#endif // CANOP_INIT_PROBLEMS_H_
