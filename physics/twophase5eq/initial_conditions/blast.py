# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""blast: a sphere (centre x_c, y_c, z_c, radius) of state m_in, P_in in a fluid m_out, P_out

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    res["x_c"] = get_real("blast", "x_c", 0.5)
    res["y_c"] = get_real("blast", "y_c", 0.5)
    res["z_c"] = get_real("blast", "z_c", 0.5)

    res["radius"] = get_real("blast", "radius", 0.25)

    res["m_in"] = get_real("blast", "m_in", 1.0)
    res["m_out"] = get_real("blast", "m_out", 1.2)

    res["P_in"] = get_real("blast", "P_in", 10.0)
    res["P_out"] = get_real("blast", "P_out", 1.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
        q = half_mixture(ip.m_in, ip.P_in)
    else:
        q = half_mixture(ip.m_out, ip.P_out)
    return q
