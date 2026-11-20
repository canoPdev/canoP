# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""yg_gradient: relative jump of the gas mass fraction

indicator: relative jump between the cells ia and ib of the ghosted blocks Ug (conservative) and Qg
(primitive, computed when NEEDS_PRIMITIVE)."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: the indicator reads the primitive variables Qg
NEEDS_PRIMITIVE = True


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = 0.0
    for k in range(1):
        ya: float = Ug[iOct][0][ia] / (Ug[iOct][0][ia] + Ug[iOct][1][ia])
        yb: float = Ug[iOct][0][ib] / (Ug[iOct][0][ib] + Ug[iOct][1][ib])
        eps = pk.fmax(eps, scalar_gradient(ya, yb))
    return eps
