# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""top_inlet: two annular jets of particles through the face ymax, free outflow elsewhere.

At ymax (wall kind 4, imposed state), with d the distance of the cell to the axis ``(x_c, z_c)``
(``|x - x_c|`` in 2D): the jet 1 (node 1) fills ``|d - R1| < r1 / 2`` with a parabolic density of
maximum ``rho1_in``, the speed ``v1`` and an angle below the horizontal ``angle1 - 0.25 s``, s in
[-1, 1] the position across the jet; the jet 2 (node 2) fills ``|d - R2| < r2 / 2`` with a parabolic
density of maximum ``rho2_in``, the speed ``v2`` and the angle ``angle2``. The jets move away from the
axis and downwards. The other faces copy the inside cells (wall kind 3).

Parameters (section ``[top_inlet]``):

- ``x_c``, ``z_c``: axis of the jets;
- ``R1``, ``r1``, ``rho1_in``, ``angle1``, ``v1``: radius, width, density, angle (radians) and
  speed of the jet 1;
- ``R2``, ``r2``, ``rho2_in``, ``angle2``, ``v2``: the same for the jet 2.
"""
import math

import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x_c"] = get_real("top_inlet", "x_c", 0.5)
    res["z_c"] = get_real("top_inlet", "z_c", 0.5) if dim == 3 else 0.0
    res["R1"] = get_real("top_inlet", "R1", 0.09)
    res["r1"] = get_real("top_inlet", "r1", 0.15)
    res["rho1_in"] = get_real("top_inlet", "rho1_in", 1.0)
    res["angle1"] = get_real("top_inlet", "angle1", 0.2 * math.pi / 2.0)
    res["v1"] = get_real("top_inlet", "v1", 1.0)
    res["R2"] = get_real("top_inlet", "R2", 0.23)
    res["r2"] = get_real("top_inlet", "r2", 0.05)
    res["rho2_in"] = get_real("top_inlet", "rho2_in", 0.9)
    res["angle2"] = get_real("top_inlet", "angle2", 0.8 * math.pi / 2.0)
    res["v2"] = get_real("top_inlet", "v2", 0.5)
    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = uadj
    if face == 3:
        q: Prim = zero_prim()
        dx: float = xa - bp.x_c
        dz: float = 0.0
        if dim == 3:
            dz = za - bp.z_c
        d: float = pk.sqrt(dx * dx + dz * dz)
        if pk.fabs(d - bp.R1) < bp.r1 / 2.0:
            s: float = (d - bp.R1) / (bp.r1 / 2.0)
            angle: float = bp.angle1 - 0.25 * s
            q.n1 = bp.rho1_in * (1.0 - s * s)
            q.V1x = dx / d * pk.cos(angle) * bp.v1
            q.V1y = -pk.sin(angle) * bp.v1
            q.V1z = dz / d * pk.cos(angle) * bp.v1
        if pk.fabs(d - bp.R2) < bp.r2 / 2.0:
            q.n2 = bp.rho2_in * (bp.R2 - bp.r2 / 2.0 - d) * (d - bp.R2 - bp.r2 / 2.0) / (bp.r2 * bp.r2) * 4.0
            q.V2x = dx / d * pk.cos(bp.angle2) * bp.v2
            q.V2y = -pk.sin(bp.angle2) * bp.v2
            q.V2z = dz / d * pk.cos(bp.angle2) * bp.v2
        u = prim_to_cons(q, p, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    if face == 3:
        return 4
    return 3
