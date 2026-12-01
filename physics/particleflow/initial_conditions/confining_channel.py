# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""confining_channel: particles in a carrier flow along x that converges towards the axis y = y_c.

The carrier velocity is ``(vx, -trans_v_grad (y - y_c), -trans_v_grad z)``; the particles start
at the carrier velocity.

Parameters (section ``[confining_channel]``):

- ``vx``: velocity of the carrier fluid along x;
- ``trans_v_grad``: transverse gradient of the carrier velocity;
- ``y_c``: axis of the channel;
- ``rho``: density of the particles.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["vx"] = get_real("confining_channel", "vx", 0.2)
    res["trans_v_grad"] = get_real("confining_channel", "trans_v_grad", 1.0)
    res["y_c"] = get_real("confining_channel", "y_c", 1.0)
    res["rho"] = get_real("confining_channel", "rho", 0.0)
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q.Ufx = ip.vx
    q.Ufy = -ip.trans_v_grad * (y - ip.y_c)
    if dim == 3:
        q.Ufz = -ip.trans_v_grad * z
    q.n1 = ip.rho
    q.V1x = q.Ufx
    q.V1y = q.Ufy
    q.V1z = q.Ufz
    return q
