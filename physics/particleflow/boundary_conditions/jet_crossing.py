# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet_crossing: two jets of particles injected through faces of the domain, vacuum elsewhere (2D).

The jet k enters through the face ``face<k>`` (0 xmin, 1 xmax, 2 ymin, 3 ymax), centred on the
coordinate ``coord<k>_c`` along the face, with the velocity ``v<k>_perp`` across the face (inwards)
and ``v<k>_para`` along it. A cell next to the face is in the jet when its centre is within
``radius<k>`` of the centre of the jet, or when the centre of the jet is along its side. Every face
imposes its ghost state (wall kind 4): the jets, or vacuum, which lets the particles leave freely.

Parameters (section ``[jet_crossing]``), for k = 1, 2:

- ``face<k>``: face of the jet;
- ``coord<k>_c``: centre of the jet along the face;
- ``radius<k>``: half width of the jet;
- ``rho<k>_in``: density of the jet;
- ``v<k>_para``, ``v<k>_perp``: velocity along and across the face.
"""
import pykokkos as pk

from physics.common import get_int, get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["face1"] = get_int("jet_crossing", "face1", 0)
    res["coord1_c"] = get_real("jet_crossing", "coord1_c", 0.1)
    res["radius1"] = get_real("jet_crossing", "radius1", 0.05)
    res["rho1_in"] = get_real("jet_crossing", "rho1_in", 1.1)
    res["v1_para"] = get_real("jet_crossing", "v1_para", 1.0)
    res["v1_perp"] = get_real("jet_crossing", "v1_perp", 1.0)
    res["face2"] = get_int("jet_crossing", "face2", 0)
    res["coord2_c"] = get_real("jet_crossing", "coord2_c", 0.9)
    res["radius2"] = get_real("jet_crossing", "radius2", 0.05)
    res["rho2_in"] = get_real("jet_crossing", "rho2_in", 1.1)
    res["v2_para"] = get_real("jet_crossing", "v2_para", -1.0)
    res["v2_perp"] = get_real("jet_crossing", "v2_perp", 1.0)
    return res


@pk.function
def add_jet(q: Prim, face: int, xa: float, ya: float, h: float, coord_c: float, radius: float, rho: float,
            v_para: float, v_perp: float) -> None:
    """Put the jet in the node 1 of q when the inside cell (xa, ya) of size h is in it."""
    # Centre of the jet on the face and its velocity
    x_c: float = coord_c
    y_c: float = coord_c
    v_x: float = v_para
    v_y: float = v_para
    if face == 0 or face == 1:
        x_c = xa - 0.5 * h
        v_x = v_perp
        if face == 1:
            x_c = xa + 0.5 * h
            v_x = -v_perp
    else:
        y_c = ya - 0.5 * h
        v_y = v_perp
        if face == 3:
            y_c = ya + 0.5 * h
            v_y = -v_perp
    centre_in_cell: int = 0
    if pk.fabs(x_c - xa) <= 0.5 * h and pk.fabs(y_c - ya) <= 0.5 * h:
        centre_in_cell = 1
    if (xa - x_c) * (xa - x_c) + (ya - y_c) * (ya - y_c) < radius * radius or centre_in_cell == 1:
        q.n1 = rho
        q.V1x = v_x
        q.V1y = v_y


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    q: Prim = zero_prim()
    if face == bp.face1:
        add_jet(q, face, xa, ya, h, bp.coord1_c, bp.radius1, bp.rho1_in, bp.v1_para, bp.v1_perp)
    if face == bp.face2:
        add_jet(q, face, xa, ya, h, bp.coord2_c, bp.radius2, bp.rho2_in, bp.v2_para, bp.v2_perp)
    return prim_to_cons(q, p, dim)


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    return 4
