// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file BoundaryConditions.h
 * \brief Boundary conditions of canoP-legacy: ghost cells and ghost face states.
 *
 * A boundary condition (callback.boundary_condition, the same on every non periodic face) is
 * described here only, for every model (the velocities are the vectors of the registry of the
 * model, see models/Variables.h). It is applied twice, as in canoP-legacy:
 * - the cells outside the domain (ghost cells) get a state (ghost_state), used by the slopes of
 *   the inside cells and by the refinement criteria (filled by BoundaryFunctor);
 * - the faces of the domain get a ghost face state and ghost gradients (WallKind), which replace
 *   the reconstruction of the ghost cell in the fluxes (scheme/WallFluxes.h).
 *
 * Differences with canoP-legacy: the ghost face state of an outflow (neuman) face is the inside
 * face state (canoP-legacy: the cell-centred state, not predicted, which creates a jump at the
 * face and spurious transverse velocities), and the ghost gradients of the reversed velocities
 * follow the mirror symmetry (canoP-legacy treats them as the other variables).
 */
#ifndef CANOP_INIT_BOUNDARY_CONDITIONS_H_
#define CANOP_INIT_BOUNDARY_CONDITIONS_H_

#include <kalypsso/core/MeshMap.h> // key_to_value
#include <kalypsso/core/orchard_key_utils.h>

#include <init/Problems.h>
#include <scheme/KernelUtils.h>

namespace canop
{

//! ghost face state and gradients of a face of the domain (canoP-legacy ghost quadrant data)
enum class WallKind : int
{
  NONE,             //!< ghost cell reconstructed as an inner cell
  REFLECT,          //!< mirror of the inside face state and gradients, normal velocity reversed
  NOSLIP,           //!< same, all the velocities reversed, wall shear of the tangential velocities
  OUTFLOW,          //!< mirror of the inside face state and gradients (zero normal gradients)
  IMPOSED,          //!< imposed cell-centred ghost state, zero gradients
  IMPOSED_PRESSURE, //!< ghost state with the imposed pressure, gradients of the inside cell
  JET               //!< jet inlet face: IMPOSED in the jet, REFLECT elsewhere
};

inline WallKind
wall_kind(BoundaryCondition bc, int face, int jet_face)
{
  switch (bc)
  {
    case BoundaryCondition::REFLECTIVE:
      return WallKind::REFLECT;
    case BoundaryCondition::NOSLIP:
      return WallKind::NOSLIP;
    case BoundaryCondition::DIRICHLET:
      return WallKind::IMPOSED;
    case BoundaryCondition::NEUMAN:
      return WallKind::OUTFLOW;
    case BoundaryCondition::POISEUILLE:
      // no-slip walls, imposed pressure at the inlet and outlet
      return face >= 2 ? WallKind::NOSLIP : WallKind::IMPOSED_PRESSURE;
    case BoundaryCondition::JET:
      return face == jet_face ? WallKind::JET : WallKind::REFLECT;
    default:
      return WallKind::NONE;
  }
}

//! real space coordinates of the center of cell c of octant key
template <size_t dim>
KOKKOS_INLINE_FUNCTION Kokkos::Array<real_t, dim>
cell_center(uint64_t key, ICoord<dim> const & c, int bx, DomainInfo const & dom, real_t scaling)
{
  const auto                 v = kalypsso::orchard_key_to_cell_coord<dim>(key, c, bx);
  Kokkos::Array<real_t, dim> x;
  for (size_t d = 0; d < dim; ++d)
    x[d] = dom.xmin[d] + scaling * v[d];
  return x;
}

//! boundary conditions of each model (canoP-legacy): the jet inlet needs the jet problem
template <typename Model>
constexpr bool
has_boundary_condition(BoundaryCondition bc)
{
  return bc != BoundaryCondition::JET or ProblemsOf<Model>::type::Jet::available;
}

template <size_t dim, typename Model>
struct BoundaryConditions
{
  using Prim = typename Model::Prim;
  using Cons = typename Model::Cons;
  using Problems = typename ProblemsOf<Model>::type;
  using JetParams = typename Problems::Jet::Params;

  BoundaryCondition          type = BoundaryCondition::NEUMAN;
  Kokkos::Array<WallKind, 6> kind; //!< per face, NONE for the periodic faces
  DomainInfo                 domain;
  real_t                     scaling = 1;
  int                        bx = 4;
  Prim                       dirichlet[NUM_FACES_MAX]; //!< imposed states (dirichlet)
  real_t                     P0 = 1, gradP = 0;        //!< imposed pressure (poiseuille inlet/outlet)
  JetParams                  jet;                      //!< jet inlet (jet)

  static BoundaryConditions
  read(Settings const &                 cm,
       DomainInfo const &               domain,
       Kokkos::Array<bool, dim> const & periodic,
       real_t                           scaling,
       int                              bx)
  {
    BoundaryConditions b;
    b.type = boundary_condition_from_name(cm.getString("callback", "boundary_condition", "neuman"));
    if (not has_boundary_condition<Model>(b.type))
      throw std::runtime_error(std::string("callback.boundary_condition = ") + name_of(BOUNDARY_CONDITIONS, b.type) +
                               " is not available for the model " + Model::NAME);
    b.domain = domain;
    b.scaling = scaling;
    b.bx = bx;
    if (b.type == BoundaryCondition::DIRICHLET)
      for (int f = 0; f < NUM_FACES_MAX; ++f)
        b.dirichlet[f] = Problems::read_dirichlet(cm, f);
    if (b.type == BoundaryCondition::POISEUILLE)
    {
      // the pressure of the initial condition (canoP-legacy used other default values)
      b.P0 = cm.getReal("poiseuille", "P0", 0.0240096);
      b.gradP = cm.getReal("poiseuille", "gradP", -8E-6);
    }
    int jet_face = -1;
    if constexpr (has_boundary_condition<Model>(BoundaryCondition::JET))
      if (b.type == BoundaryCondition::JET)
      {
        b.jet = Problems::Jet::read(cm, domain);
        jet_face = b.jet.face;
      }
    for (int face = 0; face < 6; ++face)
      b.kind[face] = WallKind::NONE;
    for (size_t d = 0; d < dim; ++d)
      if (not periodic[d])
        for (int s = 0; s < 2; ++s)
          b.kind[2 * d + s] = canop::wall_kind(b.type, int(2 * d + s), jet_face);
    return b;
  }

  //! cells of the jet inlet: within the radius, or holding the centre of the jet
  KOKKOS_INLINE_FUNCTION bool
  in_jet(XYZ<dim> const & x, real_t dx) const
  {
    if constexpr (has_boundary_condition<Model>(BoundaryCondition::JET))
      return Problems::Jet::in_jet(x, dx, jet);
    else
      return false;
  }

  //! reverse the velocities: the normal one (dir), or all of them (dir < 0)
  KOKKOS_INLINE_FUNCTION static void
  reverse_momenta(Cons & u, int dir)
  {
    for (int k = 0; k < Model::NVEL; ++k)
      for (size_t d = 0; d < dim; ++d)
        if (dir < 0 or int(d) == dir)
          u[Model::momentum(k) + d] = -u[Model::momentum(k) + d];
  }

  /**
   * State of a ghost cell (canoP-legacy bc_*), at xout, given the inside cell mirrored through
   * the face (umirror) and the inside cell adjacent to the face (uadj, at xadj).
   */
  KOKKOS_INLINE_FUNCTION Cons
  ghost_state(int                            face,
              XYZ<dim> const &               xout,
              XYZ<dim> const &               xadj,
              real_t                         dx,
              Cons const &                   umirror,
              Cons const &                   uadj,
              typename Model::Params const & mp) const
  {
    const int dir = face / 2;
    Cons      u = umirror;
    switch (type)
    {
      case BoundaryCondition::DIRICHLET:
        Model::prim_to_cons(dirichlet[face], u, mp);
        break;
      case BoundaryCondition::NEUMAN:
        u = uadj;
        break;
      case BoundaryCondition::NOSLIP:
        reverse_momenta(u, -1);
        break;
      case BoundaryCondition::POISEUILLE:
        if (face >= 2)
          reverse_momenta(u, -1);
        else
        {
          Prim q;
          Model::cons_to_prim(uadj, q, mp);
          Model::set_pressure(q, P0 + gradP * xout[IX]);
          Model::prim_to_cons(q, u, mp);
        }
        break;
      case BoundaryCondition::JET:
        if constexpr (has_boundary_condition<Model>(BoundaryCondition::JET))
        {
          if (face == jet.face and in_jet(xadj, dx))
            Model::prim_to_cons(jet.in, u, mp);
          else
            reverse_momenta(u, dir);
        }
        break;
      case BoundaryCondition::REFLECTIVE:
      default:
        reverse_momenta(u, dir);
        break;
    }
    return u;
  }

  KOKKOS_INLINE_FUNCTION bool
  has_wall(int face) const
  {
    return kind[face] != WallKind::NONE;
  }

  //! treatment of the face of the inside cell c of octant key
  KOKKOS_INLINE_FUNCTION WallKind
  wall_kind(int face, uint64_t key, ICoord<dim> const & c) const
  {
    if (kind[face] != WallKind::JET)
      return kind[face];
    const auto   x = cell_center<dim>(key, c, bx, domain, scaling);
    const real_t dx =
      kalypsso::compute_cell_length<dim>(kalypsso::orchard_key_t<dim>::level(key), bx) * scaling;
    return in_jet(x, dx) ? WallKind::IMPOSED : WallKind::REFLECT;
  }

  /**
   * Ghost face state of a face of normal dir, from the face state of the inside cell (qin) and
   * the cell-centred state of the ghost cell (qghost). The mirrored states (walls, outflow) are
   * the inside face state, reconstructed and predicted at t + dt/2 as the inside cell: the face
   * has no jump but for the reversed velocities.
   */
  KOKKOS_INLINE_FUNCTION static void
  ghost_face_state(WallKind kind, int dir, Prim const & qin, Prim const & qghost, Prim & q)
  {
    if (kind == WallKind::REFLECT or kind == WallKind::NOSLIP or kind == WallKind::OUTFLOW)
    {
      q = qin;
      // velocity reversed: the normal one, or all of them for no-slip
      if (kind != WallKind::OUTFLOW)
        for (int k = 0; k < Model::NVEL; ++k)
          for (size_t d = 0; d < dim; ++d)
            if (kind == WallKind::NOSLIP or int(d) == dir)
              q[Model::velocity(k) + d] = -q[Model::velocity(k) + d];
    }
    else if (kind == WallKind::IMPOSED or kind == WallKind::IMPOSED_PRESSURE)
      q = qghost;
  }

  /**
   * Ghost gradients of a face of normal dir, from the gradients gin and the cell-centred state qc
   * of the inside cell, for the diffusion fluxes. The mirrored states (walls, outflow) are the
   * mirror image of the inside cell: a variable that keeps its sign in the ghost has its normal
   * gradient reversed and its transverse gradients kept, a reversed velocity component the
   * opposite. At a no-slip wall the normal gradients of the tangential velocities come from the
   * wall velocity (zero) instead.
   */
  KOKKOS_INLINE_FUNCTION static void
  ghost_gradients(WallKind     kind,
                  int          dir,
                  bool         upper,
                  real_t       dx,
                  Prim const   gin[dim],
                  Prim const & qc,
                  Prim         g[dim])
  {
    for (size_t d = 0; d < dim; ++d)
      for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
        g[d][ivar] = kind == WallKind::IMPOSED ? 0 : gin[d][ivar];
    if (kind != WallKind::REFLECT and kind != WallKind::NOSLIP and kind != WallKind::OUTFLOW)
      return;
    for (int ivar = 0; ivar < Model::NPRIM; ++ivar)
      g[dir][ivar] = -g[dir][ivar];
    if (kind == WallKind::OUTFLOW)
      return;
    for (int k = 0; k < Model::NVEL; ++k)
    {
      const int qv = Model::velocity(k);
      // reversed velocity components: normal one (and tangential ones for no-slip)
      for (size_t i = 0; i < dim; ++i)
      {
        if (int(i) != dir and kind != WallKind::NOSLIP)
          continue;
        for (size_t j = 0; j < dim; ++j)
          g[j][qv + i] = -g[j][qv + i];
      }
      if (kind != WallKind::NOSLIP)
        continue;
      // ghost tangential velocity -u: (u_ghost - u) / dx * 2 with the sign of the face
      for (size_t i = 0; i < dim; ++i)
        if (int(i) != dir)
          g[dir][qv + i] = (upper ? 2 : -2) * (-qc[qv + i]) / dx;
    }
  }
};

// =============================================================================
// ghost cells: fill the cells of the outside quadrants
// =============================================================================
template <size_t dim, typename Model, typename device_t>
struct BoundaryFunctor
{
  using T = KernelTypes<dim, device_t>;
  using key_t = kalypsso::orchard_key_t<dim>;

  typename T::orchard_key_view_t  keys;
  typename T::amr_hashmap_t       hashmap;
  typename T::DataArrayBlock_t    U;
  BoundaryConditions<dim, Model> bc;
  typename Model::Params          mp;
  kalypsso::brick_size_t<dim>     brick_sizes;
  Kokkos::Array<bool, dim>        periodic;
  ICoord<dim>                     bsize;

  static void
  apply(typename T::orchard_key_view_t         keys,
        typename T::amr_hashmap_t              hashmap,
        kalypsso::AMRMeshInfo const &          info,
        typename T::DataArrayBlock_t           U,
        BoundaryConditions<dim, Model> const & bc,
        typename Model::Params const &         mp,
        kalypsso::brick_size_t<dim> const &    brick_sizes,
        Kokkos::Array<bool, dim> const &       periodic)
  {
    BoundaryFunctor f{ keys, hashmap, U, bc, mp, brick_sizes, periodic, to_icoord<dim>(U.block_size()) };
    ICoord<dim>     zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::Boundary",
                                               info.first_outside_quad_local_id(),
                                               info.total_local_number_of_outside_quads(),
                                               f.bsize,
                                               zero,
                                               f);
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct_out, ICoord<dim> const & c_out) const
  {
    const auto key_out = keys(iOct_out);

    constexpr auto is_periodic = kalypsso::get_bool_array<dim>(true);
    auto           normal = key_t::get_outside_normal(key_out, brick_sizes, is_periodic);
    normal[IX] *= key_t::is_touching_face_X(key_out);
    normal[IY] *= key_t::is_touching_face_Y(key_out);
    if constexpr (dim == 3)
      normal[IZ] *= key_t::is_touching_face_Z(key_out);

    auto key_in = key_t::get_neighbor_key_same_level(key_out, normal, brick_sizes, periodic);
    key_t::reset_outside_bits(key_in);
    const auto    status = kalypsso::key_to_value(key_in, hashmap);
    const int32_t iOct_in = status.second;

    for (int face = 0; face < 2 * int(dim); ++face)
    {
      const int  dir = face / 2;
      const bool left = (face % 2) == 0;
      if (not(key_t::is_at_domain_border(key_in, face, brick_sizes) and key_t::is_outside_dir(key_out, dir)))
        continue;

      auto c_mirror = c_out;
      c_mirror[dir] = bsize[dir] - 1 - c_out[dir];
      auto c_adj = c_out;
      c_adj[dir] = left ? 0 : bsize[dir] - 1;

      using Cons = typename Model::Cons;
      const Cons umirror = load<Cons>(U, c_mirror, iOct_in);
      const Cons uadj = load<Cons>(U, c_adj, iOct_in);

      const auto   xadj = cell_center<dim>(key_in, c_adj, bsize[IX], bc.domain, bc.scaling);
      auto         xout = cell_center<dim>(key_in, c_mirror, bsize[IX], bc.domain, bc.scaling);
      const real_t xface = left ? bc.domain.xmin[dir] : bc.domain.xmin[dir] + bc.domain.length[dir];
      xout[dir] = 2 * xface - xout[dir];
      const real_t dx = kalypsso::compute_cell_length<dim>(key_t::level(key_in), bsize[IX]) * bc.scaling;

      store(U, c_out, iOct_out, bc.ghost_state(face, xout, xadj, dx, umirror, uadj, mp));
    }
  }
};

} // namespace canop

#endif // CANOP_INIT_BOUNDARY_CONDITIONS_H_
