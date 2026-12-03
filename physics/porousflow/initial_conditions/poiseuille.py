# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""poiseuille: fluid at rest in a channel with a porous block, pressure P0 + gradP x.

The porosity is 1 outside the block x_1 < x < x_2 and eps0 inside, with smooth transitions of width
about 2 / tau::

    eps = 1 - (1 - eps0) t1 t2,   t1 = (1 + tanh(tau (x - x_1) / 2)) / 2,
                                  t2 = (1 + tanh(tau (x_2 - x) / 2)) / 2

The boundary condition poiseuille imposes the same pressure on the x faces. Parameters (section
``[poiseuille]``):

- ``m0``: density;
- ``P0``: pressure at x = 0;
- ``gradP``: pressure gradient along x;
- ``x_1``, ``x_2``: ends of the porous block;
- ``eps0``: porosity of the block;
- ``tau``: steepness of the transitions.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("poiseuille", "m0", 0.2)
    res["P0"] = get_real("poiseuille", "P0", 1.0)
    res["gradP"] = get_real("poiseuille", "gradP", -1E-5)
    res["x_1"] = get_real("poiseuille", "x_1", 3.0)
    res["x_2"] = get_real("poiseuille", "x_2", 5.0)
    res["eps0"] = get_real("poiseuille", "eps0", 0.7)
    res["tau"] = get_real("poiseuille", "tau", 50.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    t1: float = 0.5 * (1.0 + pk.tanh(ip.tau * 0.5 * (x - ip.x_1)))
    t2: float = 0.5 * (1.0 + pk.tanh(ip.tau * 0.5 * (ip.x_2 - x)))
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    q.eps = 1.0 * (1.0 - t1 * t2) + ip.eps0 * t1 * t2
    q.m = ip.m0
    q.P = ip.P0 + ip.gradP * x
    return q
