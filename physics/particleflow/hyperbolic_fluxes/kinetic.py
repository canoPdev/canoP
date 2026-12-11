# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""kinetic: kinetic flux of the two velocity nodes, upwinded node by node.

A node of density n and velocity V crosses the face from the side it leaves: the nodes of the left
face state with ``V_x > 0`` and those of the right face state with ``V_x < 0``. Each carries the
moments of its velocity, ``n V_x (1, V, V V, V_i^3)``. The velocity of the carrier fluid has no
flux. The face densities are never negative (``face_state`` of ``model.py``), and a time step within
the CFL condition keeps the moments realizable.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def node_flux(c: float, vx: float, vy: float, vz: float, dim: int, F: Cons) -> None:
    """Add to F the flux of the moments of a node of mass flux c = n V_x and velocity V."""
    F.M0 += c
    F.M1x += c * vx
    F.M1y += c * vy
    F.M2xx += c * vx * vx
    F.M2xy += c * vx * vy
    F.M2yy += c * vy * vy
    F.M3x += c * vx * vx * vx
    F.M3y += c * vy * vy * vy
    if dim == 3:
        F.M1z += c * vz
        F.M2xz += c * vx * vz
        F.M2yz += c * vy * vz
        F.M2zz += c * vz * vz
        F.M3z += c * vz * vz * vz


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Kinetic flux of the face: the flux in GL (conservative model).

    The fluxes of the two sides are summed apart, then added: the flux of the mirror image of the
    face (left and right states exchanged and mirrored) is then exactly the opposite, and symmetric
    initial conditions stay symmetric to the last bit.
    """
    FL: Cons = zero_cons()
    node_flux(qL.n1 * pk.fmax(qL.V1x, 0.0), qL.V1x, qL.V1y, qL.V1z, dim, FL)
    node_flux(qL.n2 * pk.fmax(qL.V2x, 0.0), qL.V2x, qL.V2y, qL.V2z, dim, FL)
    FR: Cons = zero_cons()
    node_flux(qR.n1 * pk.fmin(qR.V1x, 0.0), qR.V1x, qR.V1y, qR.V1z, dim, FR)
    node_flux(qR.n2 * pk.fmin(qR.V2x, 0.0), qR.V2x, qR.V2y, qR.V2z, dim, FR)
    add_cons(GL, FL)
    add_cons(GL, FR)
