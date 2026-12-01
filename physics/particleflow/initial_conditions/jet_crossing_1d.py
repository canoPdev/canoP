# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet_crossing_1d: two slabs of particles moving along x towards each other, in a carrier flow.

The slab 1 (node 1) is centred on ``x = coord1_c`` with the velocity ``(v1_para, 0)``, the slab 2
(node 2) on ``x = coord2_c`` with the velocity ``(v2_para, 0)``; a slab thinner than a cell may
miss every cell centre. The carrier velocity is uniform.

Parameters (section ``[jet_crossing_1d]``):

- ``coord1_c``, ``radius1``, ``rho1_in``, ``v1_para``: centre, half width, density and
  velocity of the slab 1;
- ``coord2_c``, ``radius2``, ``rho2_in``, ``v2_para``: the same for the slab 2;
- ``Uf_x``, ``Uf_y``, ``Uf_z``: velocity of the carrier fluid.
"""
import pykokkos as pk

from physics.common import get_real
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["coord1_c"] = get_real("jet_crossing_1d", "coord1_c", 0.1)
    res["radius1"] = get_real("jet_crossing_1d", "radius1", 0.05)
    res["rho1_in"] = get_real("jet_crossing_1d", "rho1_in", 1.1)
    res["v1_para"] = get_real("jet_crossing_1d", "v1_para", 1.0)
    res["coord2_c"] = get_real("jet_crossing_1d", "coord2_c", 0.9)
    res["radius2"] = get_real("jet_crossing_1d", "radius2", 0.05)
    res["rho2_in"] = get_real("jet_crossing_1d", "rho2_in", 1.1)
    res["v2_para"] = get_real("jet_crossing_1d", "v2_para", -1.0)
    res["Uf_x"] = get_real("jet_crossing_1d", "Uf_x", 1.0)
    res["Uf_y"] = get_real("jet_crossing_1d", "Uf_y", 1.0)
    res["Uf_z"] = get_real("jet_crossing_1d", "Uf_z", 0.0) if dim == 3 else 0.0
    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q.Ufx = ip.Uf_x
    q.Ufy = ip.Uf_y
    if dim == 3:
        q.Ufz = ip.Uf_z
    if pk.fabs(x - ip.coord1_c) < ip.radius1:
        q.n1 = ip.rho1_in
        q.V1x = ip.v1_para
    if pk.fabs(x - ip.coord2_c) < ip.radius2:
        q.n2 = ip.rho2_in
        q.V2x = ip.v2_para
    return q
