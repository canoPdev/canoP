# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""riemann_problem: two states separated by the plane x = x0

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    name = "riemann_problem"
    res = {"x0": get_real(name, "x0", 0.5)}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        res["m_" + side] = get_real(name, "m_" + side, 1.0)
        res["P_" + side] = get_real(name, "P_" + side, 0.4)
        for d in range(3):
            res["V%s_%s" % (AXES[d], side)] = \
                get_real(name, "V%s_%s" % (AXES[d], side), sign * 2.0 if d == 0 else 0.0) if d < dim else 0.0
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if x >= ip.x0:
        q.m = ip.m_right
        q.P = ip.P_right
        q.vx = ip.Vx_right
        q.vy = ip.Vy_right
        if dim == 3:
            q.vz = ip.Vz_right
    else:
        q.m = ip.m_left
        q.P = ip.P_left
        q.vx = ip.Vx_left
        q.vy = ip.Vy_left
        if dim == 3:
            q.vz = ip.Vz_left
    return q
