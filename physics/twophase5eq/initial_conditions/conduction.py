# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conduction: gaussian bump of density and pressure (centre, radius, m_c, P_c) on m_out, P_out

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    res["x_c"] = get_real("conduction", "x_c", 0.5)
    res["y_c"] = get_real("conduction", "y_c", 0.5)
    res["z_c"] = get_real("conduction", "z_c", 0.5)

    res["radius"] = get_real("conduction", "radius", 0.1)

    res["m_c"] = get_real("conduction", "m_c", 1.0)
    res["m_out"] = get_real("conduction", "m_out", 1.0)

    res["P_c"] = get_real("conduction", "P_c", 100.0)
    res["P_out"] = get_real("conduction", "P_out", 1.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    g: float = pk.exp(-dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) / (ip.radius * ip.radius))
    q = half_mixture(ip.m_out + ip.m_c * g, ip.P_out + ip.P_c * g)
    return q
