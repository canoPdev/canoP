# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""emV_gradient: relative jump of the momentum per unit volume emV = eps m V, max over the components."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    v: float = 0.0
    for d in range(dim):
        v = pk.fmax(v, scalar_gradient(Ug[iOct][2 + d][ia], Ug[iOct][2 + d][ib]))
    return v
