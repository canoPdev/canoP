# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""dirichlet: imposed state mg, ml, ag, Pg, Pl, Vg, Vl of each face (face0.mg, ...)

Cells outside the domain: ghost_state (face of the domain, xout the abscissa of the outside cell,
xa, ya, za and h the centre and size of the inside cell adjacent to the face, uadj its state,
umirror the state of the inside cell mirrored through the face). Faces of the domain: wall_kind,
the treatment of the face of the inside cell (x, y, z, h) (model.py wall_face_state). bp: the
parameters of params (BCParameters, the names of the dictionary).
"""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}
    for face in range(6):
        fs = "face%d" % face
        for k, d in (("mg", 1.0), ("ml", 1.0), ("ag", 0.0), ("Pg", 1.0), ("Pl", 1.0)):
            res[fs + "_" + k] = get_real("dirichlet", fs + "." + k, d)
        for v in ("Vg", "Vl"):
            for d in range(3):
                res[fs + "_" + v + AXES[d]] = get_real("dirichlet", fs + "." + v + AXES[d], 0.0) if d < dim else 0.0
    return res


@pk.function
def dirichlet_face(mg: float, ml: float, ag: float, Pg: float, Pl: float, vgx: float, vgy: float, vgz: float,
                   vlx: float, vly: float, vlz: float, dim: int) -> Prim:
    q: Prim = zero_prim()
    q.mg = mg
    q.ml = ml
    q.ag = ag
    q.Pg = Pg
    q.Pl = Pl
    set_vel(q, 0, 0, vgx)
    set_vel(q, 1, 0, vlx)
    set_vel(q, 0, 1, vgy)
    set_vel(q, 1, 1, vly)
    if dim == 3:
        set_vel(q, 0, 2, vgz)
        set_vel(q, 1, 2, vlz)
    return q


@pk.function
def dirichlet_state(bp: BCParameters, face: int, dim: int) -> Prim:
    """the state of the face: mg, ml, ag, Pg, Pl, Vg, Vl"""
    q: Prim = zero_prim()
    if face == 0:
        q = dirichlet_face(bp.face0_mg, bp.face0_ml, bp.face0_ag, bp.face0_Pg, bp.face0_Pl, bp.face0_Vgx,
                           bp.face0_Vgy, bp.face0_Vgz, bp.face0_Vlx, bp.face0_Vly, bp.face0_Vlz, dim)
    elif face == 1:
        q = dirichlet_face(bp.face1_mg, bp.face1_ml, bp.face1_ag, bp.face1_Pg, bp.face1_Pl, bp.face1_Vgx,
                           bp.face1_Vgy, bp.face1_Vgz, bp.face1_Vlx, bp.face1_Vly, bp.face1_Vlz, dim)
    elif face == 2:
        q = dirichlet_face(bp.face2_mg, bp.face2_ml, bp.face2_ag, bp.face2_Pg, bp.face2_Pl, bp.face2_Vgx,
                           bp.face2_Vgy, bp.face2_Vgz, bp.face2_Vlx, bp.face2_Vly, bp.face2_Vlz, dim)
    elif face == 3:
        q = dirichlet_face(bp.face3_mg, bp.face3_ml, bp.face3_ag, bp.face3_Pg, bp.face3_Pl, bp.face3_Vgx,
                           bp.face3_Vgy, bp.face3_Vgz, bp.face3_Vlx, bp.face3_Vly, bp.face3_Vlz, dim)
    elif face == 4:
        q = dirichlet_face(bp.face4_mg, bp.face4_ml, bp.face4_ag, bp.face4_Pg, bp.face4_Pl, bp.face4_Vgx,
                           bp.face4_Vgy, bp.face4_Vgz, bp.face4_Vlx, bp.face4_Vly, bp.face4_Vlz, dim)
    elif face == 5:
        q = dirichlet_face(bp.face5_mg, bp.face5_ml, bp.face5_ag, bp.face5_Pg, bp.face5_Pl, bp.face5_Vgx,
                           bp.face5_Vgy, bp.face5_Vgz, bp.face5_Vlx, bp.face5_Vly, bp.face5_Vlz, dim)
    return q


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    q: Prim = dirichlet_state(bp, face, dim)
    u: Cons = prim_to_cons(q, p, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    return 4
