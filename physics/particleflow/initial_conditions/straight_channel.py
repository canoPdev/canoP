# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""straight_channel: particles at the velocity of a uniform carrier flow along x.

Parameters (section ``[straight_channel]``):

- ``rho``: density of the particles;
- ``Uf_x``: velocity of the carrier fluid, along x.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    return {"rho": get_real("straight_channel", "rho", 0.0), "Uf_x": get_real("straight_channel", "Uf_x", 1.2)}


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q.Ufx = ip.Uf_x
    q.n1 = ip.rho
    q.V1x = ip.Uf_x
    return q
