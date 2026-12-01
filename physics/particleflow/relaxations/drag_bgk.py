# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""drag_bgk: reprojection, the drag with gravity (as ``drag``), then a BGK relaxation, exact over dt.

After the projection on the two nodes and the drag of ``drag``, every velocity relaxes to the mean
velocity ``Up = M1 / M0`` of the cell with the relaxation time ``param.tau_BGK``:
``V -> beta V + (1 - beta) Up``, ``beta = exp(-dt / tau_BGK)``, applied exactly to the moments. The
mean velocity is kept; the covariance decreases as ``beta^2``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dt: float, dim: int) -> None:
    u: Cons = prim_to_cons(qn, p, dim)
    copy_cons(w, u)
    # Drag towards Uf with the gravity: V -> alpha V + (1 - alpha) (Uf + tau g)
    alpha: float = pk.exp(-dt / p.tau)
    bx: float = (1.0 - alpha) * (w.Ufx + p.tau * gravity(p, 0))
    by: float = (1.0 - alpha) * (w.Ufy + p.tau * gravity(p, 1))
    bz: float = 0.0
    if dim == 3:
        bz = (1.0 - alpha) * (w.Ufz + p.tau * gravity(p, 2))
    affine_velocity_map(w, alpha, bx, by, bz, dim)
    # BGK: V -> beta V + (1 - beta) Up
    if w.M0 > p.thresh_rho:
        beta: float = pk.exp(-dt / p.tau_BGK)
        cx: float = (1.0 - beta) * w.M1x / w.M0
        cy: float = (1.0 - beta) * w.M1y / w.M0
        cz: float = 0.0
        if dim == 3:
            cz = (1.0 - beta) * w.M1z / w.M0
        affine_velocity_map(w, beta, cx, cy, cz, dim)
