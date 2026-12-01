# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""taylor_green: a uniform density of particles in the Taylor-Green vortices of a carrier flow.

With ``(x, y)`` the position in the domain scaled to [0, 1]^2, the carrier velocity is
``(sin(2 pi x) cos(2 pi y), -sin(2 pi y) cos(2 pi x), 0)``, evaluated in the first quarter
``[0, 1/4]^2`` and mirrored, so that the field of the cells has the symmetries of the vortices to the
last bit. The particles start at rest, or at the carrier velocity with ``warm_start``. Particles at
rest give a zero time step: set ``param.cfl_velocity`` (1 for this flow).

Parameters (section ``[taylor_green]``):

- ``rho``: density of the particles;
- ``warm_start``: 1: the particles start at the carrier velocity.
"""
import math

import pykokkos as pk

from physics.common import get_int, get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    return {"rho": get_real("taylor_green", "rho", 1.0), "warm_start": get_int("taylor_green", "warm_start", 0)}


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    xs: float = (x - domain[0]) / domain[3]
    ys: float = (y - domain[1]) / domain[4]
    # Fold the position into [0, 1/4]^2: x -> 1 - x, then x -> 1/2 - x, the same for y
    mirror_x: int = 0
    mirror_y: int = 0
    if xs > 0.5:
        xs = 1.0 - xs
        mirror_x = 1
    if ys > 0.5:
        ys = 1.0 - ys
        mirror_y = 1
    mirror_bis_x: int = 0
    mirror_bis_y: int = 0
    if xs > 0.25:
        xs = 0.5 - xs
        mirror_bis_x = 1
    if ys > 0.25:
        ys = 0.5 - ys
        mirror_bis_y = 1
    ux: float = pk.sin(2.0 * math.pi * xs) * pk.cos(2.0 * math.pi * ys)
    uy: float = -pk.sin(2.0 * math.pi * ys) * pk.cos(2.0 * math.pi * xs)
    # x -> 1/2 - x changes the sign of uy, y -> 1/2 - y that of ux; x -> 1 - x that of ux,
    # y -> 1 - y that of uy
    if mirror_bis_x == 1:
        uy = -uy
    if mirror_bis_y == 1:
        ux = -ux
    if mirror_x == 1:
        ux = -ux
    if mirror_y == 1:
        uy = -uy
    q.Ufx = ux
    q.Ufy = uy
    q.n1 = ip.rho
    if ip.warm_start == 1:
        q.V1x = ux
        q.V1y = uy
    return q
