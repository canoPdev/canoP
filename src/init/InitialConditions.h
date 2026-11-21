// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file InitialConditions.h
 * \brief Initial condition of a run (callback.initial_condition, canoP-legacy iterator_init).
 *
 * The problems of each model are written in <Model>Problems.h. The problem is chosen on the host:
 * only its parameters are read and the initialization kernel is instantiated for each problem
 * (InitFunctor<..., Problem>).
 */
#ifndef CANOP_INIT_INITIAL_CONDITIONS_H_
#define CANOP_INIT_INITIAL_CONDITIONS_H_

#include <init/BoundaryConditions.h>
#include <scheme/KernelUtils.h>

namespace canop
{

//! initial conditions of each model (canoP-legacy)
template <typename Model>
constexpr bool
has_initial_condition(InitialCondition ic)
{
  using P = typename ProblemsOf<Model>::type;
  switch (ic)
  {
    case InitialCondition::RIEMANN_PROBLEM:
      return P::RiemannProblem::available;
    case InitialCondition::BLAST:
      return P::Blast::available;
    case InitialCondition::GRESHO:
      return P::Gresho::available;
    case InitialCondition::RAYLEIGH_TAYLOR:
      return P::RayleighTaylor::available;
    case InitialCondition::POISEUILLE:
      return P::Poiseuille::available;
    case InitialCondition::CONDUCTION:
      return P::Conduction::available;
    case InitialCondition::UNDERWATER_EXPLOSION:
      return P::UnderwaterExplosion::available;
    case InitialCondition::JET:
      return P::Jet::available;
    case InitialCondition::SQUARE_TRANSPORT:
      return P::SquareTransport::available;
  }
  return false;
}

template <size_t dim, typename Model, typename device_t, typename Problem>
struct InitFunctor
{
  using T = KernelTypes<dim, device_t>;

  typename T::orchard_key_view_t keys;
  typename T::DataArrayBlock_t   U;
  typename Problem::Params       pp;
  typename Model::Params         mp;
  DomainInfo                     domain;
  real_t                         scaling;
  int                            bx;

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    const auto           x = cell_center<dim>(keys(iOct), c, bx, domain, scaling);
    typename Model::Cons u;
    Model::prim_to_cons(Problem::initial_state(x, pp), u, mp);
    store(U, c, iOct, u);
  }
};

template <size_t dim, typename Model, typename device_t>
class InitialConditions
{
public:
  using T = KernelTypes<dim, device_t>;
  using P = typename ProblemsOf<Model>::type;

  static InitialConditions
  read(Settings const & cm, DomainInfo const & domain)
  {
    InitialConditions ic;
    ic.m_ic = initial_condition_from_name(cm.getString("callback", "initial_condition", "none"));
    ic.m_domain = domain;
    if (not has_initial_condition<Model>(ic.m_ic))
      throw std::runtime_error(std::string("callback.initial_condition = ") + name_of(INITIAL_CONDITIONS, ic.m_ic) +
                               " is not available for the model " + Model::NAME);
    dispatch(ic, [&](auto problem, auto & params) { params = decltype(problem)::read(cm, domain); });
    return ic;
  }

  InitialCondition
  type() const
  {
    return m_ic;
  }

  //! initial state of the owned blocks
  void
  apply(typename T::orchard_key_view_t keys,
        typename T::DataArrayBlock_t   U,
        int32_t                        num_owned,
        typename Model::Params const & mp,
        real_t                         scaling) const
  {
    dispatch(*this, [&](auto problem, auto const & params) {
      using Functor = InitFunctor<dim, Model, device_t, decltype(problem)>;
      ICoord<dim> zero;
      for (size_t d = 0; d < dim; ++d)
        zero[d] = 0;
      for_each_cell<dim, typename T::exec_space>(
        "canop::Init",
        0,
        num_owned,
        to_icoord<dim>(U.block_size()),
        zero,
        Functor{ keys, U, params, mp, m_domain, scaling, int(U.block_size()[IX]) });
    });
  }

private:
  //! f(problem, params of the problem) for the problem of the run (self: const or not)
  template <typename Self, typename F>
  static void
  dispatch(Self & self, F && f)
  {
    switch (self.m_ic)
    {
      case InitialCondition::RIEMANN_PROBLEM:
        f(typename P::RiemannProblem{}, self.m_riemann);
        break;
      case InitialCondition::BLAST:
        f(typename P::Blast{}, self.m_blast);
        break;
      case InitialCondition::GRESHO:
        f(typename P::Gresho{}, self.m_gresho);
        break;
      case InitialCondition::RAYLEIGH_TAYLOR:
        f(typename P::RayleighTaylor{}, self.m_rayleigh_taylor);
        break;
      case InitialCondition::POISEUILLE:
        f(typename P::Poiseuille{}, self.m_poiseuille);
        break;
      case InitialCondition::CONDUCTION:
        f(typename P::Conduction{}, self.m_conduction);
        break;
      case InitialCondition::UNDERWATER_EXPLOSION:
        if constexpr (P::UnderwaterExplosion::available)
          f(typename P::UnderwaterExplosion{}, self.m_underwater);
        break;
      case InitialCondition::JET:
        if constexpr (P::Jet::available)
          f(typename P::Jet{}, self.m_jet);
        break;
      case InitialCondition::SQUARE_TRANSPORT:
        if constexpr (P::SquareTransport::available)
          f(typename P::SquareTransport{}, self.m_square);
        break;
    }
  }

  InitialCondition                         m_ic = InitialCondition::RIEMANN_PROBLEM;
  DomainInfo                               m_domain;
  typename P::RiemannProblem::Params      m_riemann;
  typename P::Blast::Params               m_blast;
  typename P::Gresho::Params              m_gresho;
  typename P::RayleighTaylor::Params      m_rayleigh_taylor;
  typename P::Poiseuille::Params          m_poiseuille;
  typename P::Conduction::Params          m_conduction;
  typename P::UnderwaterExplosion::Params m_underwater;
  typename P::Jet::Params                 m_jet;
  typename P::SquareTransport::Params     m_square;
};

} // namespace canop

#endif // CANOP_INIT_INITIAL_CONDITIONS_H_
