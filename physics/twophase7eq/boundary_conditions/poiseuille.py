# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""poiseuille: no-slip walls, imposed pressure P0 + gradP x at the inlet and outlet (x faces)

Cells outside the domain: ghost_state (face of the domain, xout the abscissa of the outside cell,
xa, ya, za and h the centre and size of the inside cell adjacent to the face, uadj its state,
umirror the state of the inside cell mirrored through the face). Faces of the domain: wall_kind,
the treatment of the face of the inside cell (x, y, z, h) (model.py wall_face_state). bp: the
parameters of params (BCParameters, the names of the dictionary).
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    res["P0"] = get_real("poiseuille", "P0", 0.0240096)
    res["gradP"] = get_real("poiseuille", "gradP", -8E-6)

    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face >= 2:
        reverse_momenta(u, -1, dim)
    else:
        q2: Prim = cons_to_prim(uadj, p, dim)
        P: float = bp.P0 + bp.gradP * xout
        q2.Pg = P
        q2.Pl = P
        u = prim_to_cons(q2, p, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 2
    if face < 2:
        kind = 5
    return kind
