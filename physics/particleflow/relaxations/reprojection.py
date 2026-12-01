# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""reprojection: projection of the moments on the two-node closure, after each time step, no drag.

The update by the fluxes and the average of the Runge-Kutta stages give realizable moments that two
nodes do not reproduce in general. The moments are replaced by those of their two nodes
(``prim_to_cons(cons_to_prim(w))``), so that each step starts from the closure: the information that
the nodes cannot carry is discarded once, instead of entering the average of the next step. The
particles move freely (no carrier flow, no gravity).
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dt: float, dim: int) -> None:
    u: Cons = prim_to_cons(qn, p, dim)
    copy_cons(w, u)
