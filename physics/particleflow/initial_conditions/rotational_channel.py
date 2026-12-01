# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""rotational_channel: a disk of particles at rest in a carrier flow in solid rotation.

The carrier velocity is ``((y - y_c) / tau_rot, -(x - x_c) / tau_rot, 0)``. Particles at rest give
a zero time step: set ``param.cfl_velocity`` (``radius / tau_rot`` and more as they spread).

Parameters (section ``[rotational_channel]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the rotation and of the disk (sphere in 3D);
- ``tau_rot``: time scale of the rotation;
- ``radius``, ``rho``: radius and density of the disk.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x_c"] = get_real("rotational_channel", "x_c", 1.0)
    res["y_c"] = get_real("rotational_channel", "y_c", 1.0)
    res["z_c"] = get_real("rotational_channel", "z_c", 0.0) if dim == 3 else 0.0
    res["tau_rot"] = get_real("rotational_channel", "tau_rot", 1.0)
    res["radius"] = get_real("rotational_channel", "radius", 0.1)
    res["rho"] = get_real("rotational_channel", "rho", 1.0)
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q.Ufx = (y - ip.y_c) / ip.tau_rot
    q.Ufy = -(x - ip.x_c) / ip.tau_rot
    if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) <= ip.radius * ip.radius:
        q.n1 = ip.rho
    return q
