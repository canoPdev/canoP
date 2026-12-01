// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file GRU.h
 * \brief All-regime GRU (Glimm Random Upwind) scheme for a sharp material colour
 *        (`simulation.gru_enabled = 1`).
 *
 * Reference: "ghost GRU", https://hal.science/hal-05315640. Ported from the branch implem-gru of
 * canoP (solver godunov_five_eq).
 *
 * The model gives a colour to each cell (`COLOUR` of `physics/<model>/gru.py`: a conservative
 * variable, the colour is 1 when it is at least 0.5, else 0), which the scheme keeps strictly 0
 * or 1. A time step is first order in space and time (forward Euler):
 *  1. the interface states of every face (physics, `gru_faces_kernel` of `physics/loops.py`):
 * normal velocity u*, pressure p*, pressure work p* u*, and the gravity terms g rho* and g rho* u*
 *     (FaceVar), from the states of the two cells;
 *  2. the upwind transport of every cell (UpdateFunctor), written as a positive combination
 *     \f$ U^{n+1} = a_c U_c + \sum_k a_k U_k \f$ of the cell and of its incoming donors (one per
 *     face, \f$ 2^{dim-1} \f$ at a face shared with finer cells):
 *     - when no incoming donor has the other colour, the upwind transport itself;
 *     - otherwise, the state of one donor (or of the cell), drawn with the probabilities
 *       \f$ a_k / (a_c + \sum_k a_k) \f$ with one global sample \f$ \omega \f$ shared by every
 * cell;
 *  3. the end of the update (physics, `gru_finish_kernel`): sharp colour of the drawn cells,
 *     non-conservative upwind transport of the colour in the others, pressure work and gravity
 *     (WorkVar).
 *
 * The samples are low-discrepancy sequences (Sampler), the same on every MPI rank. At a face shared
 * with finer cells, the coarse cell takes the fine cells adjacent to the face as donors, each with
 * the u* of its own face, and the mean of the fine faces for the pressure work: transport and
 * pressure work are conservative across the levels. After an AMR cycle (RemapFunctor), a refined
 * cell copies its parent and a coarsened cell crossed by the interface takes the state of one of
 * its children, drawn with a global sample (coherent_pick), so that straight interfaces stay
 * straight. With gravity, the states moved by the AMR (and the ghost cells copied from a coarser
 * neighbor) get the hydrostatic pressure of their new position (physics, `gru_shift_kernel` and
 * `gru_ghosts_kernel`).
 */
#ifndef CANOP_SCHEME_GRU_H_
#define CANOP_SCHEME_GRU_H_

#include <cmath>

#include <scheme/KernelUtils.h>

namespace canop
{

namespace gru
{

//! Variables of the arrays of the interface states, one array per direction (gru_faces_kernel).
enum FaceVar : int
{
  USTAR = 0,    //!< normal velocity u*
  PSTAR = 1,    //!< pressure p*
  PUSTAR = 2,   //!< pressure work p* u*
  GRHOSTAR = 3, //!< gravity along the normal times the density of the face, g rho*
  GMSTAR = 4,   //!< g rho* u*, work of the gravity
  NFACE = 5
};

//! Variables of the work array of the cells, given to gru_finish_kernel.
enum WorkVar : int
{
  DRAWN = 0,   //!< 1 when the state of the cell was drawn among its donors, else 0
  DCOLOUR = 1, //!< transport of the colour variable c in non-conservative form, sum_k a_k (c_k - c)
  DMOM = 2,    //!< DMOM + d: dt times the pressure work and gravity of the momentum d
  DENERGY = 5, //!< dt times the pressure work and gravity of the energy
  NWORK = 6
};

//! The colour of a cell: 1 when its colour variable is at least 0.5, else 0.
KOKKOS_INLINE_FUNCTION int
colour(real_t c)
{
  return c >= real_t(0.5) ? 1 : 0;
}

//! One index among n equiprobable ones, from a sample omega in [0, 1).
KOKKOS_INLINE_FUNCTION int
uniform_pick(real_t omega, int n)
{
  const int k = static_cast<int>(omega * static_cast<real_t>(n));
  return k < 0 ? 0 : (k >= n ? n - 1 : k);
}

/**
 * \brief One of n fine cells drawn coherently (AMR restriction).
 *
 * The fine cells are sorted virtually, colour 1 first, and the cell floor(omega n) of this list is
 * returned: the coarse cell gets the colour 1 with the probability n1 / n (n1 cells of colour 1).
 * omega is one global sample shared by every coarse cell, so the coarse cells crossed by a straight
 * interface take the same decision: the interface stays straight instead of becoming a comb.
 */
template <int n>
KOKKOS_INLINE_FUNCTION int
coherent_pick(real_t omega, const int (&colours)[n])
{
  int n1 = 0;
  for (int i = 0; i < n; ++i)
    n1 += colours[i];
  const int k = uniform_pick(omega, n);
  const int target = k < n1 ? 1 : 0;
  int       rank = k < n1 ? k : k - n1;
  for (int i = 0; i < n; ++i)
  {
    if (colours[i] == target)
    {
      if (rank == 0)
        return i;
      --rank;
    }
  }
  return 0;
}

/**
 * \brief Global low-discrepancy samples: Weyl sequences of increments the golden ratio (transport)
 *        and sqrt(2) - 1 (AMR), independent of each other.
 *
 * They are deterministic and advance in the same way on every MPI rank. They are not saved in the
 * restart files: a restart starts them again from `simulation.gru_omega0` and `gru_omega0_amr`.
 */
struct Sampler
{
  double omega = 0.05;     //!< last sample of the transport
  double omega_amr = 0.35; //!< last sample of the AMR restrictions

  //! Next sample of the transport (one per time step).
  real_t
  next()
  {
    omega = std::fmod(omega + 0.6180339887498949, 1.0);
    return static_cast<real_t>(omega);
  }

  //! Next sample of the AMR restrictions (one per AMR cycle).
  real_t
  next_amr()
  {
    omega_amr = std::fmod(omega_amr + 0.4142135623730951, 1.0);
    return static_cast<real_t>(omega_amr);
  }
};

/**
 * \brief Upwind transport of the owned cells, with the categorical draw at the material interface.
 *
 * Writes the transported or drawn state in Uout, and in work (WorkVar) whether the state was drawn,
 * the non-conservative transport of the colour variable c and the pressure work and gravity, used
 * by gru_finish_kernel. The colour variable (a volume fraction) follows \f$ \partial_t c + u \cdot
 * \nabla c = 0 \f$: \f$ c + \sum_k a_k (c_k - c) \f$ keeps a uniform colour exactly 0 or 1.
 */
template <size_t dim, typename device_t>
struct UpdateFunctor
{
  using T = KernelTypes<dim, device_t>;

  //! Maximum number of donors through a face: \f$ 2^{dim-1} \f$ fine cells at a coarse/fine face.
  static constexpr int NSUB = 1 << (dim - 1);
  static constexpr int NFACES = 2 * dim;

  typename T::StencilHelper_t            stencil;          //!< neighbors across the octants
  typename T::orchard_key_view_t         keys;             //!< keys of the local octants
  typename T::conformal_status_view_type conformal_status; //!< level of the neighbor of each face
  typename T::DataArrayGhostedBlock_t    Ug; //!< state with ghost cells (owned and MPI ghosts)
  typename T::DataArrayBlock_t           faces[3];   //!< interface states of each direction
  typename T::DataArrayBlock_t           Uout;       //!< transported or drawn state
  typename T::DataArrayBlock_t           work;       //!< WorkVar of the owned cells
  ICoord<dim>                            bsize;      //!< cells per block in each direction
  int                                    nvar;       //!< number of conservative variables
  int                                    colour_var; //!< index of the colour variable
  real_t                                 scaling;    //!< length of a tree
  real_t                                 dt;         //!< time step
  real_t                                 omega;      //!< global sample of the time step

  //! Update the owned octants 0 to num_owned - 1.
  static void
  apply(UpdateFunctor const & f, int32_t num_owned)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>(
      "canop::gru::Update", 0, num_owned, f.bsize, zero, f);
  }

  //! A donor cell: its coordinates in the block of octant iOct of Ug.
  struct Donor
  {
    ICoord<dim> c;
    int32_t     iOct;
  };

  //! The neighbor octant across the face (dir, side) of octant iOct is finer.
  KOKKOS_INLINE_FUNCTION bool
  neighbor_is_finer(int32_t iOct, int dir, int side) const
  {
    using cfs = kalypsso::conformal_face_status_t<dim>;
    const auto st = conformal_status(iOct);
    uint8_t    s;
    if (dir == IX)
      s = side < 0 ? cfs::face_xmin(st) : cfs::face_xmax(st);
    else if (dir == IY)
      s = side < 0 ? cfs::face_ymin(st) : cfs::face_ymax(st);
    else
    {
      if constexpr (dim == 3)
        s = side < 0 ? cfs::face_zmin(st) : cfs::face_zmax(st);
      else
        return false;
    }
    return s == kalypsso::conformal_neighbor_status::NEIGHBOR_IS_FINER;
  }

  /**
   * \brief Donors and interface states of the lower (s = 0) or upper (s = 1) face along dir of the
   *        cell c; returns the number of donors.
   *
   * At the border of a block whose neighbor is finer: the \f$ 2^{dim-1} \f$ fine cells adjacent to
   * the face, each with the u* of its own face, and the mean of the fine faces in avg. Otherwise
   * one donor, the neighbor cell (a ghost cell at the border of the block), with the face of the
   * block.
   */
  KOKKOS_INLINE_FUNCTION int
  face_donors(int32_t             iOct,
              ICoord<dim> const & c,
              int                 dir,
              int                 s,
              Donor (&donors)[NSUB],
              real_t (&ustar)[NSUB],
              real_t (&avg)[NFACE]) const
  {
    const int  side = s == 0 ? -1 : 1;
    const bool border = s == 0 ? c[dir] == 0 : c[dir] == bsize[dir] - 1;
    if (border and neighbor_is_finer(iOct, dir, side))
    {
      kalypsso::shift_t<dim> shift;
      kalypsso::coord_t<dim> coords;
      for (size_t d = 0; d < dim; ++d)
      {
        shift[d] = 0;
        coords[d] = c[d];
      }
      shift[dir] = side;
      const kalypsso::CellLocation<dim> loc{ coords, keys(iOct), iOct, false };
      const auto                        fine = stencil.getNeighLocFinerNearer(loc, shift);
      for (int v = 0; v < NFACE; ++v)
        avg[v] = 0;
      for (int k = 0; k < NSUB; ++k)
      {
        // transverse coordinates of the fine cell k
        ICoord<dim> cf;
        int         bit = 0;
        for (size_t d = 0; d < dim; ++d)
        {
          cf[d] = fine.ijk[d];
          if (int(d) == dir)
            continue;
          cf[d] = (cf[d] / 2) * 2 + ((k >> bit) & 0x1);
          ++bit;
        }
        // the lower face of the cell is the upper face of the fine cell, and the reverse
        ICoord<dim> face = cf;
        if (s == 0)
          face[dir] += 1;
        donors[k] = Donor{ cf, fine.iOct };
        ustar[k] = at<dim>(faces[dir], face, USTAR, fine.iOct);
        for (int v = 0; v < NFACE; ++v)
          avg[v] += at<dim>(faces[dir], face, v, fine.iOct) / NSUB;
      }
      return NSUB;
    }
    ICoord<dim> face = c;
    face[dir] += s;
    donors[0] = Donor{ shifted<dim>(c, dir, side), iOct };
    for (int v = 0; v < NFACE; ++v)
      avg[v] = at<dim>(faces[dir], face, v, iOct);
    ustar[0] = avg[USTAR];
    return 1;
  }

  //! Update of cell c of octant iOct.
  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    constexpr real_t eps = 1e-14;
    const real_t     h = kalypsso::compute_cell_length<dim>(
                       kalypsso::orchard_key_t<dim>::level(keys(iOct)), bsize[IX]) *
                     scaling;
    const real_t dtdx = dt / h;
    const int    colour_c = colour(at<dim>(Ug, c, colour_var, iOct));

    // donors of each face (index 2 d + s) and their coefficients in the upwind transport
    Donor  donors[NFACES][NSUB];
    real_t coef[NFACES][NSUB];
    real_t avg[NFACES][NFACE];
    int    nsub[NFACES];
    real_t coef_c = 1;
    real_t coef_total = 0;
    bool   interface = false;
    for (int dir = 0; dir < int(dim); ++dir)
    {
      for (int s = 0; s < 2; ++s)
      {
        const int f = 2 * dir + s;
        real_t    ustar[NSUB];
        nsub[f] = face_donors(iOct, c, dir, s, donors[f], ustar, avg[f]);
        // the incoming velocity is positive at the lower face, negative at the upper face
        const real_t sgn = s == 0 ? 1 : -1;
        const real_t w = real_t(1) / nsub[f];
        for (int k = 0; k < nsub[f]; ++k)
        {
          const real_t un = sgn * ustar[k];
          coef[f][k] = dtdx * w * Kokkos::fmax(un, real_t(0));
          coef_c -= dtdx * w * Kokkos::fmax(-un, real_t(0));
          coef_total += coef[f][k];
          if (coef[f][k] > eps and
              colour(at<dim>(Ug, donors[f][k].c, colour_var, donors[f][k].iOct)) != colour_c)
            interface = true;
        }
      }
    }
    // round-off (a clearly negative value means that the transport CFL condition is violated)
    if (coef_c < 0 and coef_c > real_t(-1e-13))
      coef_c = 0;

    real_t dcolour = 0;
    if (not interface)
    {
      // upwind transport away from the material interface
      const real_t cc = at<dim>(Ug, c, colour_var, iOct);
      for (int f = 0; f < NFACES; ++f)
        for (int k = 0; k < nsub[f]; ++k)
          if (coef[f][k] > 0)
            dcolour +=
              coef[f][k] * (at<dim>(Ug, donors[f][k].c, colour_var, donors[f][k].iOct) - cc);
      for (int ivar = 0; ivar < nvar; ++ivar)
      {
        real_t u = coef_c * at<dim>(Ug, c, ivar, iOct);
        for (int f = 0; f < NFACES; ++f)
          for (int k = 0; k < nsub[f]; ++k)
            if (coef[f][k] > 0)
              u += coef[f][k] * at<dim>(Ug, donors[f][k].c, ivar, donors[f][k].iOct);
        at<dim>(Uout, c, ivar, iOct) = u;
      }
    }
    else
    {
      // draw among the cell and its incoming donors, with the global sample of the time step
      coef_total += coef_c;
      int sel_f = -1; // -1: the cell itself
      int sel_k = 0;
      if (coef_total > eps)
      {
        const real_t z = omega * coef_total;
        real_t       threshold = coef_c;
        bool         found = z < threshold;
        for (int f = 0; f < NFACES and not found; ++f)
        {
          for (int k = 0; k < nsub[f] and not found; ++k)
          {
            if (coef[f][k] > 0)
            {
              // the last positive donor is kept if round-off prevents z < threshold
              sel_f = f;
              sel_k = k;
              threshold += coef[f][k];
              found = z < threshold;
            }
          }
        }
      }
      for (int ivar = 0; ivar < nvar; ++ivar)
        at<dim>(Uout, c, ivar, iOct) =
          sel_f < 0 ? at<dim>(Ug, c, ivar, iOct)
                    : at<dim>(Ug, donors[sel_f][sel_k].c, ivar, donors[sel_f][sel_k].iOct);
    }

    // pressure work and gravity, with the face states (conservative at coarse/fine faces)
    real_t dE = 0;
    for (int d = 0; d < 3; ++d)
    {
      real_t dm = 0;
      if (d < int(dim))
      {
        auto const & lo = avg[2 * d];
        auto const & up = avg[2 * d + 1];
        dm = dtdx * (lo[PSTAR] - up[PSTAR]) + dt * real_t(0.5) * (lo[GRHOSTAR] + up[GRHOSTAR]);
        dE += dtdx * (lo[PUSTAR] - up[PUSTAR]) + dt * real_t(0.5) * (lo[GMSTAR] + up[GMSTAR]);
      }
      at<dim>(work, c, DMOM + d, iOct) = dm;
    }
    at<dim>(work, c, DRAWN, iOct) = interface ? 1 : 0;
    at<dim>(work, c, DCOLOUR, iOct) = dcolour;
    at<dim>(work, c, DENERGY, iOct) = dE;
  }
};

/**
 * \brief Sharp colour through an AMR cycle, after the remap of kalypsso-core.
 *
 * - Refinement: the new cells copy their parent cell (whatever
 * `amr.cell_centered_prolongation_type`).
 * - Coarsening (`simulation.gru_coarsen`): when the \f$ 2^{dim} \f$ children of a new cell do not
 * all have the same colour, the new cell takes the state of one of them, drawn with the global
 * sample omega (coherent_pick), instead of their mean.
 *
 * offsets receives, for every moved state, its new position minus its old one (the hydrostatic
 * shift of gru_shift_kernel); it must be zero on entry.
 */
template <size_t dim, typename device_t>
struct RemapFunctor
{
  using T = KernelTypes<dim, device_t>;
  using key_t = kalypsso::orchard_key_t<dim>;

  typename T::DataArrayBlock_t   Uold;        //!< state on the mesh before the cycle
  typename T::DataArrayBlock_t   Unew;        //!< state remapped by kalypsso-core, modified here
  typename T::DataArrayBlock_t   offsets;     //!< new minus old position of the moved states
  typename T::amr_hashmap_t      hashmap_old; //!< key -> index of the octants before the cycle
  typename T::orchard_key_view_t keys_new;    //!< keys of the octants after the cycle
  ICoord<dim>                    bsize;       //!< cells per block in each direction
  int                            nvar;        //!< number of conservative variables
  int                            colour_var;  //!< index of the colour variable
  real_t                         scaling;     //!< length of a tree
  bool                           coarsen;     //!< coherent draw on coarsening
  real_t                         omega;       //!< global sample of the AMR cycle

  //! Process the owned octants 0 to num_owned - 1 of the new mesh.
  static void
  apply(RemapFunctor const & f, int32_t num_owned)
  {
    ICoord<dim> zero;
    for (size_t d = 0; d < dim; ++d)
      zero[d] = 0;
    for_each_cell<dim, typename T::exec_space>("canop::gru::Remap", 0, num_owned, f.bsize, zero, f);
  }

  KOKKOS_INLINE_FUNCTION void
  operator()(int32_t iOct, ICoord<dim> const & c) const
  {
    const auto key_new = keys_new(iOct);
    // same octant: nothing to do
    if (hashmap_old.valid_at(hashmap_old.find(key_new)))
      return;
    const real_t h = kalypsso::compute_cell_length<dim>(key_t::level(key_new), bsize[IX]) * scaling;

    // refinement: copy of the parent cell
    auto index = hashmap_old.find(key_t::father(key_new));
    if (hashmap_old.valid_at(index))
    {
      const int32_t iOct_old = hashmap_old.value_at(index);
      const auto    fid = static_cast<int>(key_t::family_id(key_new));
      ICoord<dim>   cold;
      for (size_t d = 0; d < dim; ++d)
        cold[d] = c[d] / 2 + ((fid >> d) & 0x1) * (bsize[d] / 2);
      for (int ivar = 0; ivar < nvar; ++ivar)
        at<dim>(Unew, c, ivar, iOct) = at<dim>(Uold, cold, ivar, iOct_old);
      // from the center of the coarse cell to that of the fine cell
      for (size_t d = 0; d < dim; ++d)
        at<dim>(offsets, c, int(d), iOct) = ((c[d] & 0x1) - real_t(0.5)) * h;
      return;
    }

    // coarsening
    if (not coarsen)
      return;
    index = hashmap_old.find(key_t::eldest_child(key_new));
    if (not hashmap_old.valid_at(index))
      return;
    // child octant of the 2^dim fine cells (the children are contiguous)
    int32_t ichild = 0;
    for (size_t d = 0; d < dim; ++d)
      if (c[d] >= bsize[d] / 2)
        ichild |= 1 << d;
    const int32_t iOct_old = hashmap_old.value_at(index) + ichild;

    constexpr int nfine = 1 << dim;
    ICoord<dim>   cfine[nfine];
    int           colours[nfine];
    int           n1 = 0;
    for (int i = 0; i < nfine; ++i)
    {
      for (size_t d = 0; d < dim; ++d)
      {
        const int v = 2 * c[d] + ((i >> d) & 0x1);
        cfine[i][d] = v >= bsize[d] ? v - bsize[d] : v;
      }
      colours[i] = colour(at<dim>(Uold, cfine[i], colour_var, iOct_old));
      n1 += colours[i];
    }
    // one colour: the mean of kalypsso-core is kept
    if (n1 == 0 or n1 == nfine)
      return;
    const int pick = coherent_pick<nfine>(omega, colours);
    for (int ivar = 0; ivar < nvar; ++ivar)
      at<dim>(Unew, c, ivar, iOct) = at<dim>(Uold, cfine[pick], ivar, iOct_old);
    // from the center of the fine cell to that of the coarse cell (fine cells of size h / 2)
    for (size_t d = 0; d < dim; ++d)
      at<dim>(offsets, c, int(d), iOct) = -(((pick >> d) & 0x1) - real_t(0.5)) * real_t(0.5) * h;
  }
};

} // namespace gru

} // namespace canop

#endif // CANOP_SCHEME_GRU_H_
