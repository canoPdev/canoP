# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""poiseuille: density m0, pressure P0 + gradP x, at rest

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """the parameters, read in the input file"""
    name = "poiseuille"
    return {"m0": get_real(name, "m0", 1.0), "P0": get_real(name, "P0", 0.0240096),
            "gradP": get_real(name, "gradP", -8E-6)}


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    q = half_mixture(ip.m0, ip.P0 + ip.gradP * x)
    return q
