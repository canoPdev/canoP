# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""backward_facing_step: inflow above the step at xmin, imposed pressure at xmax, no-slip walls.

On the face xmin, above ``y_step`` the ghost cells hold the inflow state (m0, P0, porosity 1) with the
velocity ``U_m`` (``inflow = 0``) or the parabolic profile ``6 U_m (y - y_step) (y_top - y) /
(y_top - y_step)^2`` of mean U_m (``inflow = 1``) (imposed state, wall kind 4); below it is a slip
wall (wall kind 1). On the face xmax the ghost cells take the state of the adjacent inside cell with
the pressure P0 (imposed pressure, wall kind 5). The other faces are no-slip walls (wall kind 2).
Parameters (section ``[backward_facing_step]``, read also by the initial condition
backward_facing_step):

- ``m0``, ``P0``: density and pressure of the inflow, pressure of the outlet;
- ``U_m``: mean velocity of the inflow;
- ``inflow``: 1 parabolic profile, 0 uniform;
- ``y_step``, ``y_top``: heights of the step and of the channel.
"""
import pykokkos as pk

from physics.common import get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("backward_facing_step", "m0", 1.0)
    res["P0"] = get_real("backward_facing_step", "P0", 100.0)
    res["U_m"] = get_real("backward_facing_step", "U_m", 1.0)
    res["inflow"] = get_int("backward_facing_step", "inflow", 1)
    res["y_step"] = get_real("backward_facing_step", "y_step", 1.0)
    res["y_top"] = get_real("backward_facing_step", "y_top", 2.0)

    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face == 0:
        if ya >= bp.y_step:
            vx: float = bp.U_m
            if bp.inflow == 1:
                hs: float = bp.y_top - bp.y_step
                vx = 6 * bp.U_m * (ya - bp.y_step) * (bp.y_top - ya) / (hs * hs)
            q: Prim = Prim(bp.m0, bp.P0, 0.0, vx, 0.0, 0.0, 1.0)
            u = prim_to_cons(q, p, dim)
        else:
            reverse_momenta(u, 0, dim)
    elif face == 1:
        q2: Prim = cons_to_prim(uadj, p, dim)
        q2.P = bp.P0
        u = prim_to_cons(q2, p, dim)
    else:
        reverse_momenta(u, -1, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 2
    if face == 0:
        kind = 1
        if y >= bp.y_step:
            kind = 4
    elif face == 1:
        kind = 5
    return kind
