# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""focusing_ring: a ring of particles moving towards its centre, no carrier flow.

In the ring ``radius <= r <= radius + thickness`` around ``(x_c, y_c)``, r being the distance to the
centre, the particles move towards the centre with the velocity ``-(dx, dy) / (dx^2 + dy^2)``
(dx, dy: position from the centre) and cross there: a particle at r reaches the centre at
``t = r^2 / 2``. In 3D the ring is a spherical shell and the velocity stays in the plane (x, y).

Parameters (section ``[focusing_ring]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the ring;
- ``radius``, ``thickness``: inner radius and thickness of the ring;
- ``rho``: density of the ring.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x_c"] = get_real("focusing_ring", "x_c", 1.0)
    res["y_c"] = get_real("focusing_ring", "y_c", 1.0)
    res["z_c"] = get_real("focusing_ring", "z_c", 0.0) if dim == 3 else 0.0
    res["radius"] = get_real("focusing_ring", "radius", 0.6)
    res["thickness"] = get_real("focusing_ring", "thickness", 0.3)
    res["rho"] = get_real("focusing_ring", "rho", 1.0)
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    r2: float = dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim)
    rout: float = ip.radius + ip.thickness
    if r2 >= ip.radius * ip.radius:
        if r2 <= rout * rout:
            dx: float = x - ip.x_c
            dy: float = y - ip.y_c
            q.n1 = ip.rho
            q.V1x = -dx / (dx * dx + dy * dy)
            q.V1y = -dy / (dx * dx + dy * dy)
    return q
