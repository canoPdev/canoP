# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""drag: reprojection, then the drag towards the carrier velocity Uf with the gravity, exact over dt.

After each time step, the moments are projected on their two nodes (as ``reprojection``), then each
particle follows ``dV/dt = (Uf - V) / tau + g`` (``param.tau``, ``param.gravity_x``,
``param.gravity_y``, ``param.gravity_z``) during the time step dt, Uf constant:
``V -> alpha V + (1 - alpha) (Uf + tau g)``, ``alpha = exp(-dt / tau)``. This affine map is applied
exactly to the moments: they stay realizable and on the two nodes for any dt / tau. The drag is
split from the transport (Lie splitting), outside the average of the stages at ``time_order = 2``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dt: float, dim: int) -> None:
    u: Cons = prim_to_cons(qn, p, dim)
    copy_cons(w, u)
    alpha: float = pk.exp(-dt / p.tau)
    bx: float = (1.0 - alpha) * (w.Ufx + p.tau * gravity(p, 0))
    by: float = (1.0 - alpha) * (w.Ufy + p.tau * gravity(p, 1))
    bz: float = 0.0
    if dim == 3:
        bz = (1.0 - alpha) * (w.Ufz + p.tau * gravity(p, 2))
    affine_velocity_map(w, alpha, bx, by, bz, dim)
