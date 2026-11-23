# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mE_gradient: relative jump of the total energy (canoP-legacy)

indicator: relative jump between the cells ia and ib of the ghosted blocks Ug (conservative) and Qg
(primitive, computed when NEEDS_PRIMITIVE)."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: the indicator reads the primitive variables Qg
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    mE: float = scalar_gradient(Ug[iOct][2 + dim][ia], Ug[iOct][2 + dim][ib])
    return mE
