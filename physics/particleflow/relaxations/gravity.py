# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gravity: reprojection, then the gravity alone, every velocity shifted by ``g dt``, exact.

After each time step, the moments are projected on their two nodes (as ``reprojection``), then every
velocity moves by ``g dt`` (``param.gravity_x``, ``param.gravity_y``, ``param.gravity_z``), exactly
on the moments (Lie splitting from the transport).
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dt: float, dim: int) -> None:
    u: Cons = prim_to_cons(qn, p, dim)
    copy_cons(w, u)
    gz: float = 0.0
    if dim == 3:
        gz = gravity(p, 2) * dt
    affine_velocity_map(w, 1.0, gravity(p, 0) * dt, gravity(p, 1) * dt, gz, dim)
