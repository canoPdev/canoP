# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mV_gradient: relative jump of the mixture momentum, max over the components (canoP-legacy)

indicator: relative jump between the cells ia and ib of the ghosted blocks Ug (conservative) and Qg
(primitive, computed when NEEDS_PRIMITIVE)."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: the indicator reads the primitive variables Qg
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    IEG: int = 1 + dim
    IML: int = 2 + dim
    IEL: int = 3 + 2 * dim
    IAG: int = 4 + 2 * dim
    mV: float = 0.0
    for d in range(dim):
        mV = pk.fmax(mV, scalar_gradient(Ug[iOct][1 + d][ia] + Ug[iOct][3 + dim + d][ia],
                                         Ug[iOct][1 + d][ib] + Ug[iOct][3 + dim + d][ib]))
    return mV
