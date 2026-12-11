# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""left_inlet: two jets of particles through the face xmin, free outflow at xmax, walls elsewhere.

At xmin (wall kind 4, imposed state), a cell is in the jet k when its centre is within ``radius<k>``
of the centre ``(x<k>_c, y<k>_c, z<k>_c)`` of the jet, or when that centre is in the cell; the jets
take the node 1 (the jet 2 where they overlap), with the density ``rho<k>_in`` and the velocity
``v<k>_in``. The node 2 carries a background of density ``rho`` at the carrier velocity. At xmax the
ghost cells copy the inside cells (wall kind 3); the other faces reflect the particles (wall kind 1).

Parameters (section ``[left_inlet]``), for k = 1, 2:

- ``x<k>_c``, ``y<k>_c``, ``z<k>_c``: centre of the jet on the face xmin;
- ``radius<k>``: radius of the jet;
- ``rho<k>_in``: density of the jet;
- ``v<k>x_in``, ``v<k>y_in``, ``v<k>z_in``: velocity of the jet;
- ``rho``: density of the background.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x1_c"] = get_real("left_inlet", "x1_c", 0.0)
    res["y1_c"] = get_real("left_inlet", "y1_c", 0.18)
    res["z1_c"] = get_real("left_inlet", "z1_c", 0.02) if dim == 3 else 0.0
    res["radius1"] = get_real("left_inlet", "radius1", 0.01)
    res["rho1_in"] = get_real("left_inlet", "rho1_in", 1.0)
    res["v1x_in"] = get_real("left_inlet", "v1x_in", 1.0)
    res["v1y_in"] = get_real("left_inlet", "v1y_in", -1.0)
    res["v1z_in"] = get_real("left_inlet", "v1z_in", 0.5) if dim == 3 else 0.0
    res["x2_c"] = get_real("left_inlet", "x2_c", 0.0)
    res["y2_c"] = get_real("left_inlet", "y2_c", 0.02)
    res["z2_c"] = get_real("left_inlet", "z2_c", 0.02) if dim == 3 else 0.0
    res["radius2"] = get_real("left_inlet", "radius2", 0.01)
    res["rho2_in"] = get_real("left_inlet", "rho2_in", 1.0)
    res["v2x_in"] = get_real("left_inlet", "v2x_in", 1.0)
    res["v2y_in"] = get_real("left_inlet", "v2y_in", 1.0)
    res["v2z_in"] = get_real("left_inlet", "v2z_in", 0.5) if dim == 3 else 0.0
    res["rho"] = get_real("left_inlet", "rho", 0.0)
    return res


@pk.function
def in_jet(xa: float, ya: float, za: float, h: float, x_c: float, y_c: float, z_c: float, radius: float,
           dim: int) -> int:
    """Return 1 when the cell of centre (xa, ya, za) and size h is in the jet of centre (x_c, y_c, z_c)."""
    inside: int = 0
    if pk.fabs(x_c - xa) <= 0.5 * h and pk.fabs(y_c - ya) <= 0.5 * h:
        inside = 1
        if dim == 3 and pk.fabs(z_c - za) > 0.5 * h:
            inside = 0
    if dist2(xa, ya, za, x_c, y_c, z_c, dim) < radius * radius:
        inside = 1
    return inside


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = uadj
    if face == 0:
        q: Prim = zero_prim()
        if in_jet(xa, ya, za, h, bp.x1_c, bp.y1_c, bp.z1_c, bp.radius1, dim) == 1:
            q.n1 = bp.rho1_in
            q.V1x = bp.v1x_in
            q.V1y = bp.v1y_in
            q.V1z = bp.v1z_in
        if in_jet(xa, ya, za, h, bp.x2_c, bp.y2_c, bp.z2_c, bp.radius2, dim) == 1:
            q.n1 = bp.rho2_in
            q.V1x = bp.v2x_in
            q.V1y = bp.v2y_in
            q.V1z = bp.v2z_in
        q.n2 = bp.rho
        q.V2x = uadj.Ufx
        q.V2y = uadj.Ufy
        q.V2z = uadj.Ufz
        q.Ufx = uadj.Ufx
        q.Ufy = uadj.Ufy
        q.Ufz = uadj.Ufz
        u = prim_to_cons(q, p, dim)
    elif face != 1:
        u = umirror
        reflect_moments(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    if face == 0:
        return 4
    if face == 1:
        return 3
    return 1
