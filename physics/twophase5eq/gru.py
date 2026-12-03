# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""GRU: the model twophase5eq in the all-regime GRU scheme (``simulation.gru_enabled = 1``).

GRU (Glimm Random Upwind, https://hal.science/hal-05315640, ``src/scheme/GRU.h``) keeps the gas
volume fraction ag strictly 0 (liquid) or 1 (gas): the colour of a cell is 1 when ag >= 0.5. Away
from the interface it is an upwind transport at the velocity u* of the faces, with the pressure
work of p*; at the interface a cell takes the state of one of its incoming donors, drawn at random.

Interface state of a face, along its normal x, from the states qL and qR of its two cells (first
order), with the impedance ``a = K max(mL cL, mR cR)`` (``param.K``) and ``m* = (mL + mR) / 2``::

    u*    = (uL + uR) / 2 - (PR - PL - m* g h) / (2 a)
    theta = min(|u*| / max(cL, cR), 1)  (param.lowmach_correction_enabled, else 1)
    P*    = (PL + PR) / 2 - theta a (uR - uL) / 2

``g h`` is the gravity along the normal (``param.gravity_*``) times the distance between the
centres of the cells. With the source ``dt g m*`` of the momentum at the faces (``src/scheme/GRU.h``),
the discrete hydrostatic equilibrium ``PR - PL = m* g h``, at rest, is exactly preserved: the
gravity is in the scheme, ``physics.source`` must be none.

The functions called by the kernels of the GRU scheme (``physics/loops.py``):

- ``gru_star(qL, qR, p, gh, dim, s)``: the interface state (``s.u`` = u*, ``s.p`` = P*,
  ``s.rho`` = m*);
- ``gru_gravity(p, d)``: the component d of the gravity;
- ``gru_hydrostatic(q, gdx)``: the pressure of a state moved by a distance dx, ``P + m g.dx`` (ghost
  cells of the walls and of the coarse/fine faces, states moved by the AMR);
- ``gru_finish(w, uc, drawn, dag, dm0, dm1, dm2, dE, p, dim)``: the end of the update of a cell.
"""
import pykokkos as pk

from .model import *  # noqa: F401,F403 (states and physics of the model)

# The colour of a cell: the conservative variable ag (colour 1 when ag >= 0.5)
COLOUR = "ag"


# GruStar (fields u, p, rho) is written by physics.common in the file of each kernel of the GRU scheme
@pk.function
def gru_star(qL: Prim, qR: Prim, p: Params, gh: float, dim: int,
             s: GruStar) -> None:  # pylint: disable=undefined-variable
    """Interface state of a face along x: u*, P* and the density m* of the face."""
    mL: float = qL.mg + qL.ml
    mR: float = qR.mg + qR.ml
    cL: float = soundspeed(qL, p)
    cR: float = soundspeed(qR, p)
    a: float = p.K * pk.fmax(mL * cL, mR * cR)
    s.rho = 0.5 * (mL + mR)
    s.u = 0.5 * (qL.vx + qR.vx) - 0.5 * (qR.P - qL.P - s.rho * gh) / a
    theta: float = 1.0
    if p.lowmach != 0:
        theta = pk.fmin(pk.fabs(s.u) / pk.fmax(cL, cR), 1.0)
    s.p = 0.5 * (qL.P + qR.P) - 0.5 * (qR.vx - qL.vx) * a * theta


@pk.function
def gru_gravity(p: Params, d: int) -> float:
    """Return the component d of the gravity."""
    return gravity(p, d)


@pk.function
def gru_hydrostatic(q: Prim, gdx: float) -> None:
    """Move the state q by dx in hydrostatic equilibrium: gdx = g.dx, P += m g.dx."""
    q.P += (q.mg + q.ml) * gdx


@pk.function
def gru_finish(w: Cons, uc: Cons, drawn: int, dag: float, dm0: float, dm1: float, dm2: float, dE: float, p: Params,
               dim: int) -> None:
    """End of the update of a cell: w is its transported or drawn state, uc its state at the beginning of the step.

    A drawn state gets the sharp colour of its ag: pure gas or pure liquid of the same density. Otherwise
    the volume fraction follows ``d_t ag + V.grad(ag) = 0`` in upwind form, ``ag + dag`` with
    ``dag = sum_k a_k (ag_k - ag)`` over the incoming donors k, which keeps a uniform ag exactly 0 or 1;
    ag stays in [0, 1] and the partial densities non-negative. Then the pressure work and the gravity
    of the momentum and of the energy.
    """
    if drawn == 1:
        c: float = 0.0
        if w.ag >= 0.5:
            c = 1.0
        m: float = w.mg + w.ml
        w.ag = c
        w.mg = m * c
        w.ml = m * (1.0 - c)
    else:
        w.ag = pk.fmin(1.0, pk.fmax(0.0, uc.ag + dag))
        w.mg = pk.fmax(0.0, w.mg)
        w.ml = pk.fmax(0.0, w.ml)
    w.mx += dm0
    w.my += dm1
    if dim == 3:
        w.mz += dm2
    w.E += dE
