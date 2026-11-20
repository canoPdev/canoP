# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gravity: rate source of the gravity param.gravity_x, y, z (model.py gravity)

source: w += dt S(q), q the state at the beginning of the stage."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def source(w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None:
    m: float = q.mg + q.ml
    for d in range(dim):
        set_mom(w, d, mom(w, d) + gravity(p, d) * m * dt)
        w.E += gravity(p, d) * m * vel(q, d) * dt
