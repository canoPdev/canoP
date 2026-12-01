# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""neuman: free outflow on every face of the domain.

The ghost cells copy the adjacent inside cell, and the face states of the flux use the outflow
treatment (wall kind 3): the nodes leaving the domain cross the face, and those of the copy moving
inwards come in.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """No parameters."""
    return {}


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = uadj
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    return 3
