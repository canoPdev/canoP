# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""beavers_joseph: fluid at rest over a porous layer, pressure P0 + gradP x (Beavers and Joseph 1967).

The porosity is eps0 in the layer y < y0 and 1 above, with a smooth transition of width about
1 / tau::

    eps = eps0 (1 - t) + t,   t = (1 + tanh(tau (y - y0))) / 2

The boundary condition beavers_joseph imposes the same pressure on the x faces. Parameters (section
``[beavers_joseph]``):

- ``m0``: density;
- ``P0``: pressure at x = 0;
- ``gradP``: pressure gradient along x;
- ``y0``: top of the porous layer;
- ``eps0``: porosity of the layer;
- ``tau``: steepness of the transition.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("beavers_joseph", "m0", 0.2)
    res["P0"] = get_real("beavers_joseph", "P0", 1.000008)
    res["gradP"] = get_real("beavers_joseph", "gradP", -1E-6)
    res["y0"] = get_real("beavers_joseph", "y0", 0.5)
    res["eps0"] = get_real("beavers_joseph", "eps0", 0.7)
    res["tau"] = get_real("beavers_joseph", "tau", 50.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    t: float = 0.5 * (1.0 + pk.tanh(ip.tau * (y - ip.y0)))
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    q.eps = ip.eps0 * (1.0 - t) + 1.0 * t
    q.m = ip.m0
    q.P = ip.P0 + ip.gradP * x
    return q
