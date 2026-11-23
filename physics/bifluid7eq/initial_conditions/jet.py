# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: the fluid at rest (the jet comes from the boundary condition jet)

initial_state: the primitive state at x, y, z; ip: the parameters of params (ICParameters, the
names of the dictionary)."""
import pykokkos as pk

from physics.common import AXES, get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def _state(res, section, suffix, defaults, velocity=None):
    """rhog, rhol, ag, Pg, Pl, Vx, Vy, Vz of a state: res[<name><suffix>]"""
    for k, d in zip(("rhog", "rhol", "ag", "Pg", "Pl"), defaults):
        res[k + suffix] = get_real(section, k + suffix, d)
    for a, v in zip(AXES, velocity or [0.0, 0.0, 0.0]):
        res["V" + a + suffix] = v
    return res


def params(dim):
    """the parameters, read in the input file"""
    return _state({}, "jet", "_out", (856.2, 856.2, 0.995, 1.0E5, 1.0E5))


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q = two_phase_state(ip.rhog_out, ip.rhol_out, ip.ag_out, ip.Pg_out, ip.Pl_out, ip.Vx_out, ip.Vy_out, ip.Vz_out, dim)
    return q
