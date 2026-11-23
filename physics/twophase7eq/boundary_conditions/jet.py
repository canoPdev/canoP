# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: inlet state (jet.rhog_in, rhol_in, ag_in, Pg_in, Pl_in, V_in) in a disc (centre x_c,
y_c, z_c, radius) of the face jet.face, reflective walls elsewhere

Cells outside the domain: ghost_state (face of the domain, xout the abscissa of the outside cell,
xa, ya, za and h the centre and size of the inside cell adjacent to the face, uadj its state,
umirror the state of the inside cell mirrored through the face). Faces of the domain: wall_kind,
the treatment of the face of the inside cell (x, y, z, h) (model.py wall_face_state). bp: the
parameters of params (BCParameters, the names of the dictionary).
"""
import pykokkos as pk

from physics.common import get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    res["face"] = get_int("jet", "face", 0)

    res["x_c"] = get_real("jet", "x_c", 0.0)
    res["y_c"] = get_real("jet", "y_c", 0.5)
    res["z_c"] = get_real("jet", "z_c", 0.5)

    res["radius"] = get_real("jet", "radius", 0.05)

    res["rhog_in"] = get_real("jet", "rhog_in", 170.65)
    res["rhol_in"] = get_real("jet", "rhol_in", 170.65)
    res["ag_in"] = get_real("jet", "ag_in", 0.005)
    res["Pg_in"] = get_real("jet", "Pg_in", 1.8E7)
    res["Pl_in"] = get_real("jet", "Pl_in", 1.8E7)
    res["Vx_in"] = get_real("jet", "Vx_in", 0.0)
    res["Vy_in"] = get_real("jet", "Vy_in", 0.0)
    res["Vz_in"] = get_real("jet", "Vz_in", 0.0)

    return res


@pk.function
def in_jet(x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    """cells of the jet inlet: within the radius of the centre, or holding the centre of the jet"""
    centre_in_cell: int = 1
    if bp.x_c < x - 0.5 * h or bp.x_c > x + 0.5 * h:
        centre_in_cell = 0
    if bp.y_c < y - 0.5 * h or bp.y_c > y + 0.5 * h:
        centre_in_cell = 0
    d2: float = 0.0
    d2 += (x - bp.x_c) * (x - bp.x_c)
    d2 += (y - bp.y_c) * (y - bp.y_c)
    if dim == 3:
        if bp.z_c < z - 0.5 * h or bp.z_c > z + 0.5 * h:
            centre_in_cell = 0
        d2 += (z - bp.z_c) * (z - bp.z_c)
    if d2 < bp.radius * bp.radius or centre_in_cell == 1:
        return 1
    return 0


@pk.function
def jet_state(bp: BCParameters, dim: int) -> Prim:
    """the inlet state: rhog, rhol, ag, Pg, Pl, V"""
    return two_phase_state(bp.rhog_in, bp.rhol_in, bp.ag_in, bp.Pg_in, bp.Pl_in, bp.Vx_in, bp.Vy_in, bp.Vz_in, dim)


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face == bp.face and in_jet(xa, ya, za, h, bp, dim) == 1:
        q3: Prim = jet_state(bp, dim)
        u = prim_to_cons(q3, p, dim)
    else:
        reverse_momenta(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 1
    if face == bp.face and in_jet(x, y, z, h, bp, dim) == 1:
        kind = 4
    return kind
