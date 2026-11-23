# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: the fluid at rest (the jet comes from the boundary condition jet)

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
    return _state({}, "jet", "_out", (856.2, 0.0, 1.0, 1.0E5))


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    q = rest_state(ip.mg_out, ip.ml_out, ip.ag_out, ip.P_out)
    return q
