# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""sine: a sine wave of density advected at uniform velocity and pressure, for convergence studies.

``m = m0 + amplitude sin(2 pi x / L_x) sin(2 pi y / L_y)`` (``x`` and ``y`` from the lower corner
of the domain), pressure ``P0`` and velocity ``(vx, vy)`` everywhere. In a periodic domain, the
solution of the Euler equations is this wave moved by ``(vx, vy) t``. Parameters (section
``[sine]``):

- ``m0``, ``amplitude``: mean density and amplitude of the wave;
- ``P0``: pressure;
- ``vx``, ``vy``: velocity.
"""
import math

import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("sine", "m0", 1.0)
    res["amplitude"] = get_real("sine", "amplitude", 0.2)
    res["P0"] = get_real("sine", "P0", 1.0)
    res["vx"] = get_real("sine", "vx", 1.0)
    res["vy"] = get_real("sine", "vy", 1.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sx: float = pk.sin(2.0 * math.pi * (x - domain[0]) / domain[3])
    sy: float = pk.sin(2.0 * math.pi * (y - domain[1]) / domain[4])
    q.m = ip.m0 + ip.amplitude * sx * sy
    q.P = ip.P0
    q.vx = ip.vx
    q.vy = ip.vy
    return q
