# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""underwater_explosion: gas (up) above water (down, y < y0), a bubble of hot gas (in) of
radius in the water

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
    uw = "underwater_explosion"
    res = {"x_c": get_real(uw, "x_c", 0.5), "y_c": get_real(uw, "y_c", 0.375), "z_c": get_real(uw, "z_c", 0.5),
           "radius": get_real(uw, "radius", 0.05), "y0": get_real(uw, "y0", 0.5)}
    _state(res, uw, "_up", (1.27, 1.27, 0.995, 1.0E5, 1.0E5))
    _state(res, uw, "_down", (1.0E3, 1.0E3, 0.005, 1.0E5, 1.0E5))
    _state(res, uw, "_in", (1.27E3, 1.27E3, 0.995, 8.29E8, 8.29E8))
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    if y < ip.y0:
        if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
            q = two_phase_state(ip.rhog_in, ip.rhol_in, ip.ag_in, ip.Pg_in, ip.Pl_in, ip.Vx_in, ip.Vy_in, ip.Vz_in, dim)
        else:
            q = two_phase_state(ip.rhog_down, ip.rhol_down, ip.ag_down, ip.Pg_down, ip.Pl_down,
                                ip.Vx_down, ip.Vy_down, ip.Vz_down, dim)
    else:
        q = two_phase_state(ip.rhog_up, ip.rhol_up, ip.ag_up, ip.Pg_up, ip.Pl_up, ip.Vx_up, ip.Vy_up, ip.Vz_up, dim)
    return q
