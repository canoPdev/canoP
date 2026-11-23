# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""rayleigh_taylor: heavy fluid m_up above light fluid m_down (interface x0, pressure P0 at
the interface, hydrostatic with param.gravity_x), velocity perturbation of the interface

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import math

import pykokkos as pk

from physics.common import get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    res = {}

    if get_int("rayleigh_taylor", "randomEnabled", 0):
        raise ValueError("rayleigh_taylor.randomEnabled = 1 is not available with pykokkos")
    get_int("rayleigh_taylor", "rand_seed", 12)

    res["m_down"] = get_real("rayleigh_taylor", "m_down", 1.0)
    res["m_up"] = get_real("rayleigh_taylor", "m_up", 2.0)

    res["gravity_x"] = get_real("param", "gravity_x", -0.1)

    res["x0"] = get_real("rayleigh_taylor", "x0", 1.5)
    res["P0"] = get_real("rayleigh_taylor", "P0", 1.0)
    res["amplitude"] = get_real("rayleigh_taylor", "amplitude", 0.01)
    res["mode"] = float(get_int("rayleigh_taylor", "perturb_mode", 1))
    res["width"] = get_real("rayleigh_taylor", "perturb_width", 0.05)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    m: float = ip.m_up
    if x < ip.x0:
        m = ip.m_down
    q = half_mixture(m, ip.P0 + m * ip.gravity_x * (x - ip.x0))
    zz: float = 0.0
    if dim == 3:
        zz = z
    v: float = (ip.amplitude * pk.cos(ip.mode * 2 * math.pi * y / domain[4])
                * pk.cos(ip.mode * 2 * math.pi * zz / domain[5])
                * pk.exp(-(x - ip.x0) * (x - ip.x0) / 2 / ip.width / ip.width))
    q.vgx = v
    q.vlx = v
    return q
