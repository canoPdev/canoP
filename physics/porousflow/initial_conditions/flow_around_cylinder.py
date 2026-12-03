# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""flow_around_cylinder: fluid at rest around a porous cylinder (axis along z).

The porosity is eps0 in the disc of centre (x_c, y_c) and radius R, and 1 outside, with a smooth
transition of width 0.1 R::

    eps = 1 - (1 - eps0) t,   t = (1 + tanh((R - r) / (0.1 R))) / 2

with r the distance to the axis. The density is m0 and the pressure P0; the boundary condition
flow_around_cylinder brings the inflow. Parameters (section ``[flow_around_cylinder]``):

- ``m0``, ``P0``: density and pressure;
- ``x_c``, ``y_c``: centre of the cylinder;
- ``radius``: radius R of the cylinder;
- ``eps0``: porosity of the cylinder.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("flow_around_cylinder", "m0", 1.0)
    res["P0"] = get_real("flow_around_cylinder", "P0", 100.0)
    res["x_c"] = get_real("flow_around_cylinder", "x_c", 0.5)
    res["y_c"] = get_real("flow_around_cylinder", "y_c", 0.5)
    res["radius"] = get_real("flow_around_cylinder", "radius", 0.1)
    res["eps0"] = get_real("flow_around_cylinder", "eps0", 0.4)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    dx: float = pk.fabs(x - ip.x_c)
    dy: float = pk.fabs(y - ip.y_c)
    r: float = pk.sqrt(dx * dx + dy * dy)
    t: float = 0.5 * (1.0 + pk.tanh((ip.radius - r) / (0.1 * ip.radius)))
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    q.eps = 1.0 * (1.0 - t) + ip.eps0 * t
    q.m = ip.m0
    q.P = ip.P0
    return q
