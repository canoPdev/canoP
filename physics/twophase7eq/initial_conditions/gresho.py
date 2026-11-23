# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gresho: Gresho vortex (centre x_c, y_c, density m, Mach number mach)

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    res["x_c"] = get_real("gresho", "x_c", 0.5)
    res["y_c"] = get_real("gresho", "y_c", 0.5)

    res["m"] = get_real("gresho", "m", 1.0)
    res["mach"] = get_real("gresho", "mach", 0.01)

    return res


@pk.function
def gresho_utheta(r: float) -> float:
    if r < 0.2:
        return 5. * r
    if r < 0.4:
        return 2. - 5. * r
    return 0.


@pk.function
def gresho_pressure(r: float, P0: float) -> float:
    if r < 0.2:
        return P0 + 5. * 5. * r * r / 2.
    if r < 0.4:
        return P0 + 5. * 5. * r * r / 2. + 4. * (1. - 5. * r + pk.log(5. * r))
    return P0 - 2. + pk.log(4. * 4.)


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    dxv: float = x - ip.x_c
    dyv: float = y - ip.y_c
    r: float = pk.sqrt(dxv * dxv + dyv * dyv)
    theta: float = pk.atan2(dyv, dxv)
    utheta: float = gresho_utheta(r)
    q = half_mixture(ip.m, gresho_pressure(r, ip.m / (ip.mach * ip.mach)))
    q.vgx = -utheta * pk.sin(theta)
    q.vlx = q.vgx
    q.vgy = utheta * pk.cos(theta)
    q.vly = q.vgy
    return q
