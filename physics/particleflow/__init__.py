# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Model particleflow: a disperse phase of particles (spray), quadrature method of moments (QMOM).

The particles of a cell are described by moments of their velocity distribution f(v), up to the
third order: the mass ``M0``, the momentum ``M1``, the full second-order tensor ``M2`` and the
diagonal third-order moments ``M3_i = int v_i^3 f``. The closure approximates f by two weighted
velocity nodes (quadrature with two nodes)::

    f(v) = n1 delta(v - V1) + n2 delta(v - V2)

The moments are those of the kinetic equation of the particles, transported at their velocity,
dragged towards the velocity ``Uf`` of a carrier fluid (given in each cell, constant in time:
one-way coupling) with the relaxation time ``tau`` and accelerated by the gravity ``g``::

    d_t f + v.grad_x f + div_v(f ((Uf - v) / tau + g)) = 0

for example ``d_t M0 + div(M1) = 0`` and ``d_t M1 + div(M2) = (M0 Uf - M1) / tau + M0 g``; the
fluxes of the highest moments are those of the two nodes (``hyperbolic_fluxes/kinetic.py``). Each
time step:

- the face fluxes are the kinetic fluxes of the nodes, upwinded node by node; at second order in
  space, only the densities n1, n2 of the nodes are reconstructed at the faces, the velocities of the
  cell being kept (quasi-second order, Vikas et al. 2011), which keeps the moments realizable;
- after the time integration (after the average of the stages at ``time_order = 2``), the moments
  are projected on the two-node closure, then the drag and the gravity are integrated exactly over
  the time step (``physics.relaxation``: ``reprojection`` alone, ``drag``, ``gravity`` or
  ``drag_bgk``): they move every velocity of the distribution by the same affine map, so the moments
  stay on the two nodes. The drag is split from the transport (Lie splitting).

The time step is ``cfl h / max(sum_d |V1_d|, sum_d |V2_d|, cfl_velocity)``. In a stage, with the
velocities at its start, the outflow of a node from a cell stays below its density (the moments stay
realizable) for ``cfl <= 1`` at first order in space, ``cfl <= 2/3`` with the minmod limiter and
``cfl <= 1/2`` with the other limiters; the second stage of ``time_order = 2`` keeps the time step of
the first, so take a margin.

canoP legacy applied the drag in each stage, before the average of the stages: the average of two
distributions whose velocities differ changes the weights of the nodes after the reprojection, and
the drag is exact only to first order in ``dt / tau``. Applied once after the time step, it is exact
for a uniform state at any order in time and for any ``dt / tau``.

Ported from the model ``particlefluid`` of canoP legacy (branch
``48-temporary-spray-model-implementation-as-an-independent-model``).

Variables, in the order of the arrays of canoP (names of the outputs and checkpoints), d being the
dimension and ``M2`` stored as its lower triangle (``xx, xy, yy`` in 2D, ``xx, xy, yy, xz, yz, zz``
in 3D)::

    conservative  M0, M1_<i>, M2_<ij>, M3_<i>, Uf_<i>
    primitive     n1, n2, V1_<i>, V2_<i>, Uf_<i>
    derived       Up_<i> (mean velocity), a_<ij> (covariance of the velocity),
                  a_<iii> (third-order central moments)

The nodes are labelled so that ``n1 >= n2``.

Parameters (section ``[param]``):

- ``tau``: relaxation time of the drag (``relaxations/drag.py``, ``relaxations/drag_bgk.py``);
- ``tau_BGK``: relaxation time of the velocities to their mean (``relaxations/drag_bgk.py``);
- ``gravity_x``, ``gravity_y``, ``gravity_z``: gravity (``relaxations/drag.py``,
  ``relaxations/drag_bgk.py``, ``relaxations/gravity.py``);
- ``cfl_velocity``: lower bound of the velocity of the time step, for particles at rest at the start
  (in a carrier flow, take its maximum ``sum_d |Uf_d|``);
- ``energy_preserving``: 1: replace the cross correlation ``a_ij`` by ``sign(a_ij) sqrt(a_ii a_jj)``
  in the inversion, which keeps the energy of the moments (experimental);
- ``thresh_rho``: densities below it are vacuum;
- ``thresh_var``: below this trace of the covariance, the cell has a single node.
"""
from physics.common import AXES, get_int, get_real


def sym_names(dim):
    """Return the suffixes of the components of a symmetric tensor, in the order of the arrays.

    Lower triangle, row by row: ``xx, xy, yy`` in 2D, ``xx, xy, yy, xz, yz, zz`` in 3D.
    """
    return [AXES[j] + AXES[i] for i in range(dim) for j in range(i + 1)]


def variables(dim):
    """Return the variables of the model.

    ``conservative`` and ``primitive``: the variables in the order of the arrays of canoP, also the
    names of the outputs and checkpoints; ``derived``: the derived output fields (``derived_field``
    of ``model.py``); ``nonconservative``: whether the left and right fluxes of a face differ
    (non-conservative products).
    """
    axes = AXES[:dim]
    return {"conservative": (["M0"] + ["M1_" + a for a in axes] + ["M2_" + s for s in sym_names(dim)]
                             + ["M3_" + a for a in axes] + ["Uf_" + a for a in axes]),
            "primitive": ["n1", "n2"] + ["V1_" + a for a in axes] + ["V2_" + a for a in axes]
                         + ["Uf_" + a for a in axes],
            "derived": (["Up_" + a for a in axes] + ["a_" + s for s in sym_names(dim)]
                        + ["a_" + a * 3 for a in axes]),
            "nonconservative": False}


def params(dim):
    """Return the parameters of the model, ``{name: value}``.

    The kernels read them through the class ``ModelParameters`` (``make_params`` of ``model.py``).
    """
    res = {}

    res["tau"] = get_real("param", "tau", 1.0)
    res["tau_BGK"] = get_real("param", "tau_BGK", 1.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["cfl_velocity"] = get_real("param", "cfl_velocity", 0.0)
    res["energy_preserving"] = get_int("param", "energy_preserving", 0)

    res["thresh_rho"] = get_real("param", "thresh_rho", 1e-12)
    res["thresh_var"] = get_real("param", "thresh_var", 1e-9)

    return res
