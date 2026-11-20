# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""velocity_relaxation: instantaneous relaxation towards the mass averaged velocity

relaxation: projection of w on the equilibrium, qn the primitive state of w."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def velocity_relaxation(w: Cons, qn: Prim, eg: Eos, el: Eos, dim: int) -> None:
    """instantaneous relaxation towards the mass averaged velocity V: the kinetic energy lost,
    sum_k mk (vk - V)^2 / 2, heats the phases"""
    eking: float = 0.0
    cinetg: float = 0.0
    cinetl: float = 0.0
    Vrelax: List[float] = [0.0, 0.0, 0.0]
    for d in range(dim):
        Vrelax[d] = (qn.mg * vel(qn, 0, d) + qn.ml * vel(qn, 1, d)) / (qn.mg + qn.ml)
        eking += 0.5 * Vrelax[d] * Vrelax[d]
        cinetg += 0.5 * (Vrelax[d] - vel(qn, 0, d)) * (Vrelax[d] - vel(qn, 0, d))
        cinetl += 0.5 * (Vrelax[d] - vel(qn, 1, d)) * (Vrelax[d] - vel(qn, 1, d))
    eintg: float = eos_eint(qn.mg / qn.ag, qn.Pg, eg)
    eintl: float = eos_eint(qn.ml / (1.0 - qn.ag), qn.Pl, el)
    for d in range(dim):
        set_mom(w, 0, d, qn.mg * Vrelax[d])
        set_mom(w, 1, d, qn.ml * Vrelax[d])
    w.Eg = qn.mg * (eintg + cinetg + eking)
    w.El = qn.ml * (eintl + cinetl + eking)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dim: int) -> None:
    velocity_relaxation(w, qn, p.eg, p.el, dim)
