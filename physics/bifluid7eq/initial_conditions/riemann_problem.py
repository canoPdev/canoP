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
    for side in ("_left", "_right"):
        m = get_real(name, "m" + side, 1.0)
        P = get_real(name, "P" + side, 1.0)
        res.update({"rhog" + side: m, "rhol" + side: m, "ag" + side: get_real(name, "ag" + side, 0.5),
                    "Pg" + side: P, "Pl" + side: P})
        for a in AXES:
            res["V" + a + side] = get_real(name, "V%s%s" % (a, side), 0.0)
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    if x >= ip.x0:
        q = two_phase_state(ip.rhog_right, ip.rhol_right, ip.ag_right, ip.Pg_right, ip.Pl_right,
                            ip.Vx_right, ip.Vy_right, ip.Vz_right, dim)
    else:
        q = two_phase_state(ip.rhog_left, ip.rhol_left, ip.ag_left, ip.Pg_left, ip.Pl_left,
                            ip.Vx_left, ip.Vy_left, ip.Vz_left, dim)
    return q
