# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""bump: a Gaussian bump of particles with a uniform velocity, one node.

Parameters (section ``[bump]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the bump;
- ``radius``: radius, ``n1 = rho exp(-r^2 / radius^2)``;
- ``rho``: density at the centre;
- ``v_x``, ``v_y``, ``v_z``: velocity of the particles.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x_c"] = get_real("bump", "x_c", 0.5)
    res["y_c"] = get_real("bump", "y_c", 0.5)
    res["z_c"] = get_real("bump", "z_c", 0.5) if dim == 3 else 0.0
    res["radius"] = get_real("bump", "radius", 0.1)
    res["rho"] = get_real("bump", "rho", 0.9)
    res["v_x"] = get_real("bump", "v_x", 1.1)
    res["v_y"] = get_real("bump", "v_y", 1.2)
    res["v_z"] = get_real("bump", "v_z", 1.3) if dim == 3 else 0.0
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q.n1 = ip.rho * pk.exp(-dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) / (ip.radius * ip.radius))
    q.V1x = ip.v_x
    q.V1y = ip.v_y
    if dim == 3:
        q.V1z = ip.v_z
    return q
