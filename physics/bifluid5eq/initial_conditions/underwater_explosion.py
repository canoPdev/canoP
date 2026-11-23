# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""underwater_explosion: gas (up) above water (down, y < y0), a bubble of hot gas (in) of
radius in the water

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def _state(res, section, suffix, defaults):
    """mg, ml, ag, P of a state: res[<name><suffix>]"""
    for k, d in zip(("mg", "ml", "ag", "P"), defaults):
        res[k + suffix] = get_real(section, k + suffix, d)
    return res


def params(dim):
    """the parameters, read in the input file"""
    uw = "underwater_explosion"
    res = {"x_c": get_real(uw, "x_c", 0.5), "y_c": get_real(uw, "y_c", 0.375), "z_c": get_real(uw, "z_c", 0.5),
           "radius": get_real(uw, "radius", 0.05), "y0": get_real(uw, "y0", 0.5)}
    _state(res, uw, "_up", (1.27, 0.0, 1.0, 1.0E5))
    _state(res, uw, "_down", (0.0, 1.0E3, 0.0, 1.0E5))
    _state(res, uw, "_in", (1.27E3, 0.0, 1.0, 8.29E8))
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if y < ip.y0:
        if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
            q = rest_state(ip.mg_in, ip.ml_in, ip.ag_in, ip.P_in)
        else:
            q = rest_state(ip.mg_down, ip.ml_down, ip.ag_down, ip.P_down)
    else:
        q = rest_state(ip.mg_up, ip.ml_up, ip.ag_up, ip.P_up)
    return q
