# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""backward_facing_step: fluid at rest in a channel whose step is a porous block.

The porosity is eps0 in the rectangle of centre (x_c, y_c) and sides Lx, Ly, and 1 outside, with
smooth transitions of widths 0.01 Lx and 0.04 Ly::

    eps = 1 - (1 - eps0) tx ty,   tx = (1 + tanh((Lx / 2 - |x - x_c|) / (0.01 Lx))) / 2
                                  ty = (1 + tanh((Ly / 2 - |y - y_c|) / (0.04 Ly))) / 2

The density is m0 and the pressure P0; the boundary condition backward_facing_step brings the
inflow above the step. Parameters (section ``[backward_facing_step]``):

- ``m0``, ``P0``: density and pressure;
- ``x_c``, ``y_c``: centre of the porous block;
- ``Lx``, ``Ly``: sides of the block;
- ``eps0``: porosity of the block.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["m0"] = get_real("backward_facing_step", "m0", 1.0)
    res["P0"] = get_real("backward_facing_step", "P0", 100.0)
    res["x_c"] = get_real("backward_facing_step", "x_c", 2.0)
    res["y_c"] = get_real("backward_facing_step", "y_c", 0.5)
    res["Lx"] = get_real("backward_facing_step", "Lx", 4.0)
    res["Ly"] = get_real("backward_facing_step", "Ly", 1.0)
    res["eps0"] = get_real("backward_facing_step", "eps0", 0.4)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    tx: float = 0.5 * (1.0 + pk.tanh((ip.Lx / 2.0 - pk.fabs(x - ip.x_c)) / (0.01 * ip.Lx)))
    ty: float = 0.5 * (1.0 + pk.tanh((ip.Ly / 2.0 - pk.fabs(y - ip.y_c)) / (0.01 * ip.Ly * 4.0)))
    t: float = tx * ty
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    q.eps = 1.0 * (1.0 - t) + ip.eps0 * t
    q.m = ip.m0
    q.P = ip.P0
    return q
