# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""plug_flow: inflow at xmin, outflow at xmax, slip walls on the other faces (porous plug in a channel).

Plug flow of Betchen, Straatman and Thompson (Numer. Heat Transfer A 49, 2006). The ghost cells of
the face xmin hold the inflow state: the density m0 and the velocity (Vx_in, 0, 0), with the
pressure and the porosity of the adjacent inside cell (imposed state, wall kind 4). The face xmax
is an outflow (wall kind 3) and the other faces are slip walls (wall kind 1). Parameters (section
``[plug_flow]``, read also by the initial condition plug_flow):

- ``m0``: density of the inflow;
- ``Vx_in``: velocity of the inflow.

canoP 2.x took the pressure of the inflow from a state mixing the inflow and the inside cell; it
is here that of the inside cell.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("plug_flow", "m0", 101325.0 / (287.0 * 300.0))
    res["Vx_in"] = get_real("plug_flow", "Vx_in", 1.5)

    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face == 0:
        q: Prim = cons_to_prim(uadj, p, dim)
        q.m = bp.m0
        q.vx = bp.Vx_in
        q.vy = 0.0
        q.vz = 0.0
        u = prim_to_cons(q, p, dim)
    elif face == 1:
        u = uadj
    else:
        reverse_momenta(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 1
    if face == 0:
        kind = 4
    elif face == 1:
        kind = 3
    return kind
