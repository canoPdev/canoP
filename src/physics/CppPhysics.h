// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file CppPhysics.h
 * \brief The physics of a model with the C++ kernels (simulation.physics = cpp, the default): the
 *        models of src/models, the problems and boundary conditions of src/init, the kernels of
 *        src/scheme.
 */
#ifndef CANOP_PHYSICS_CPP_PHYSICS_H_
#define CANOP_PHYSICS_CPP_PHYSICS_H_

#include <stdexcept>
#include <string>

#include <init/BoundaryConditions.h>
#include <init/InitialConditions.h>
#include <physics/Physics.h>
#include <scheme/ConsToPrim.h>
#include <scheme/Fluxes.h>
#include <scheme/RefineFlags.h>
#include <scheme/Sources.h>
#include <scheme/TimeStep.h>
#include <scheme/WallFluxes.h>
#include <settings/Settings.h>

namespace canop
{

template <size_t dim, typename Model, typename device_t>
class CppPhysics : public Physics<dim, Model, device_t>
{
public:
  using Base = Physics<dim, Model, device_t>;
  using typename Base::Block;
  using typename Base::Ghosted;
  using typename Base::Mesh;
  using T = KernelTypes<dim, device_t>;

  //! the geometry of the domain: mesh (keys, hashmap) not yet built
  CppPhysics(Settings const & settings, Mesh const & geometry)
    : m_opt(SchemeOptions::read(settings))
    , m_mp(Model::Params::read(settings))
    , m_ic(InitialConditions<dim, Model, device_t>::read(settings, geometry.domain))
    , m_bc(BoundaryConditions<dim, Model>::read(settings, geometry.domain, geometry.periodic, geometry.scaling, geometry.bx))
    , m_refine(refine_criterion<Model>(settings.getString("callback", "refine_condition", "any_gradient")))
    , m_eps_refine(settings.getReal("amr", "epsilon_refine", 0.01))
    , m_eps_coarsen(settings.getReal("amr", "epsilon_coarsen", 0.001))
  {
    if (not Model::supports(m_opt.hyperbolic))
      throw std::runtime_error(std::string("callback.hydrodynamics_flux = ") + name_of(HYPERBOLIC_FLUXES, m_opt.hyperbolic) +
                               " is not available for the model " + Model::NAME);
  }

  void
  initial_condition(Mesh const & mesh, Block U) override
  {
    m_ic.apply(mesh.keys, U, mesh.num_owned(), m_mp, mesh.scaling);
  }

  void
  fill_boundaries(Mesh const & mesh, Block U) override
  {
    BoundaryFunctor<dim, Model, device_t>::apply(
      mesh.keys, mesh.hashmap, mesh.info, U, m_bc, m_mp, mesh.brick_sizes, mesh.periodic);
  }

  void
  cons_to_prim(Ghosted Ug, Ghosted Qg, int32_t num_octants) override
  {
    ConsToPrimFunctor<dim, Model, device_t>::apply(Ug, Qg, num_octants, m_mp);
  }

  void
  cons_to_prim_blocks(Block U, Block Q, int32_t num_octants) override
  {
    ConsToPrimFunctor<dim, Model, device_t>::apply_blocks(U, Q, num_octants, m_mp);
  }

  real_t
  max_inv_dt(Mesh const & mesh, Block U) override
  {
    return InvDtFunctor<dim, Model, device_t>::apply(mesh.keys, U, mesh.info, mesh.scaling, m_mp, m_opt);
  }

  void
  fluxes(Mesh const & mesh, int dir, Ghosted Ug, Ghosted Qg, Ghosted const S[3], Block FluxesL, Block FluxesR, real_t dt)
    override
  {
    const int32_t                       num_all = mesh.num_owned() + mesh.num_ghosts;
    FluxesFunctor<dim, Model, device_t> flux{ mesh.keys, Ug,  Qg,  { S[0], S[1], S[2] }, FluxesL, FluxesR, m_mp,
                                              m_opt,     dir, dt, mesh.scaling,          mesh.bx };
    flux.apply(num_all);
    WallFluxesFunctor<dim, Model, device_t, BoundaryConditions<dim, Model>>::apply(flux, m_bc, mesh.brick_sizes, num_all);
  }

  void
  sources(Block Uin, Block Uout, int32_t num_owned, real_t dt) override
  {
    SourcesFunctor<dim, Model, device_t>::apply(Uin, Uout, num_owned, dt, m_mp, m_opt, false);
  }

  void
  relaxations(Block Uold, Block Unew, int32_t num_owned, real_t dt) override
  {
    SourcesFunctor<dim, Model, device_t>::apply(Uold, Unew, num_owned, dt, m_mp, m_opt, true);
  }

  bool
  refine_needs_primitive() const override
  {
    return m_refine.needs_primitive();
  }

  void
  refine_flags(Mesh const & mesh, Ghosted Ug, Ghosted Qg, typename T::amrflags_view_t flags) override
  {
    RefineFlagsFunctor<dim, Model, device_t>::apply(mesh.keys,
                                                    Ug,
                                                    Qg,
                                                    flags,
                                                    mesh.num_owned(),
                                                    m_refine,
                                                    m_mp,
                                                    mesh.level_min,
                                                    mesh.level_max,
                                                    m_eps_refine,
                                                    m_eps_coarsen);
  }

  typename Model::Params const &
  model_params() const
  {
    return m_mp;
  }

private:
  SchemeOptions                           m_opt;
  typename Model::Params                  m_mp;
  InitialConditions<dim, Model, device_t> m_ic;
  BoundaryConditions<dim, Model>          m_bc;
  RefineCriterion                         m_refine;
  real_t                                  m_eps_refine, m_eps_coarsen;
};

} // namespace canop

#endif // CANOP_PHYSICS_CPP_PHYSICS_H_
