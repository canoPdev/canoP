# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""plug_flow: fluid at rest in a channel with a porous plug (Betchen, Straatman and Thompson 2006).

The porosity is 1 for x < x_1 and x > x_2, eps0 in the plug between, with smooth transitions of
width about 2 / tau::

    eps = (t1 + t2) + eps0 (1 - t1 - t2),   t1 = (1 + tanh(tau (x_1 - x) / 2)) / 2,
                                            t2 = (1 + tanh(tau (x - x_2) / 2)) / 2

The density is m0 and the pressure P0; the boundary condition plug_flow brings the inflow.
Parameters (section ``[plug_flow]``):

- ``m0``, ``P0``: density and pressure;
- ``x_1``, ``x_2``: ends of the plug;
- ``eps0``: porosity of the plug;
- ``tau``: steepness of the transitions.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("plug_flow", "m0", 101325.0 / (287.0 * 300.0))
    res["P0"] = get_real("plug_flow", "P0", 101325.0)
    res["x_1"] = get_real("plug_flow", "x_1", 3.0)
    res["x_2"] = get_real("plug_flow", "x_2", 5.0)
    res["eps0"] = get_real("plug_flow", "eps0", 0.7)
    res["tau"] = get_real("plug_flow", "tau", 50.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    t1: float = 0.5 * (1.0 + pk.tanh(ip.tau * 0.5 * (ip.x_1 - x)))
    t2: float = 0.5 * (1.0 + pk.tanh(ip.tau * 0.5 * (x - ip.x_2)))
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    q.eps = 1.0 * (t1 + t2) + ip.eps0 * (1 - t1 - t2)
    q.m = ip.m0
    q.P = ip.P0
    return q
