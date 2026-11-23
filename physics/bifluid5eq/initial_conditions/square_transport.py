# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""square_transport: a square of gas (m_in) in liquid (m_out) transported at velocity V

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    sq = "square_transport"
    res = {a + "min": get_real(sq, a + "min", 0.2) for a in AXES}
    res.update({a + "max": get_real(sq, a + "max", 0.5) for a in AXES})
    res.update({"m_in": get_real(sq, "m_in", 2.0), "m_out": get_real(sq, "m_out", 1.0), "P": get_real(sq, "P", 10.0),
                "Vx": get_real(sq, "Vx", 0.5), "Vy": get_real(sq, "Vy", 0.25), "Vz": get_real(sq, "Vz", 0.0)})
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    inside: int = 1
    if x < ip.xmin or x >= ip.xmax:
        inside = 0
    if y < ip.ymin or y >= ip.ymax:
        inside = 0
    if dim == 3:
        if z < ip.zmin or z >= ip.zmax:
            inside = 0
    if inside == 1:
        q = Prim(ip.m_in, 0.0, ip.P, 0.0, 1.0, 0.0, 0.0, 0.0)
    else:
        q = Prim(0.0, ip.m_out, ip.P, 0.0, 0.0, 0.0, 0.0, 0.0)
    q.vx = ip.Vx
    q.vy = ip.Vy
    if dim == 3:
        q.vz = ip.Vz
    return q
