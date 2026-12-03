# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""flow_around_cylinder: uniform inflow at xmin, imposed pressure at xmax, slip walls elsewhere.

The ghost cells of the face xmin hold the inflow state (m0, P0, velocity (U_m, 0, 0), porosity 1;
imposed state, wall kind 4). On the face xmax they take the state of the adjacent inside cell with
the pressure P0 (imposed pressure, wall kind 5). The other faces are slip walls (wall kind 1).
Parameters (section ``[flow_around_cylinder]``, read also by the initial condition
flow_around_cylinder):

- ``m0``, ``P0``: density and pressure of the inflow, pressure of the outlet;
- ``U_m``: velocity of the inflow.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("flow_around_cylinder", "m0", 1.0)
    res["P0"] = get_real("flow_around_cylinder", "P0", 100.0)
    res["U_m"] = get_real("flow_around_cylinder", "U_m", 1.0)

    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face == 0:
        q: Prim = Prim(bp.m0, bp.P0, 0.0, bp.U_m, 0.0, 0.0, 1.0)
        u = prim_to_cons(q, p, dim)
    elif face == 1:
        q2: Prim = cons_to_prim(uadj, p, dim)
        q2.P = bp.P0
        u = prim_to_cons(q2, p, dim)
    else:
        reverse_momenta(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 1
    if face == 0:
        kind = 4
    elif face == 1:
        kind = 5
    return kind
