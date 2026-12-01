# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""reflective: specular reflection of the particles on every face of the domain.

The ghost cells mirror the inside cells, the moments odd in the normal velocity reversed, and the
face states of the flux reverse the normal velocity of the nodes (wall kind 1): no mass crosses the
faces.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """No parameters."""
    return {}


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    reflect_moments(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    return 1
