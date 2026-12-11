# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""any_gradient: max of the relative jumps of the density M0 and of the momentum M1 of the particles."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
    for d in range(dim):
        eps = pk.fmax(eps, scalar_gradient(Ug[iOct][1 + d][ia], Ug[iOct][1 + d][ib]))
    return eps
