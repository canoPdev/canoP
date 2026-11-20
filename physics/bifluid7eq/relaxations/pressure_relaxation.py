# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""pressure_relaxation: instantaneous relaxation towards a common pressure

relaxation: projection of w on the equilibrium, qn the primitive state of w."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def pressure_relaxation(w: Cons, qn: Prim, eg: Eos, el: Eos, dim: int) -> None:
    """instantaneous relaxation towards a common pressure"""
    ag: float = qn.ag
    al: float = 1.0 - qn.ag
    B: float = (ag - qn.mg * eg.b) / eg.gamma + (al - qn.ml * el.b) / el.gamma
    Ag: float = (qn.Pg + eg.pinf) / eg.gamma * (ag - qn.mg * eg.b) / B
    Al: float = (qn.Pl + el.pinf) / el.gamma * (al - qn.ml * el.b) / B
    dA: float = Al - Ag - (el.pinf - eg.pinf)
    Prelax: float = 0.5 * (Ag + Al - (eg.pinf + el.pinf)) + pk.sqrt(0.25 * dA * dA + Ag * Al)
    rhog_relax: float = 1.0 / (ag / qn.mg + (eg.b - ag / qn.mg) * (1.0 - (qn.Pg + eg.pinf) / (Prelax + eg.pinf))
                               / eg.gamma)
    rhol_relax: float = 1.0 / (al / qn.ml + (el.b - al / qn.ml) * (1.0 - (qn.Pl + el.pinf) / (Prelax + el.pinf))
                               / el.gamma)
    eking: float = 0.0
    ekinl: float = 0.0
    for d in range(dim):
        eking += 0.5 * vel(qn, 0, d) * vel(qn, 0, d)
        ekinl += 0.5 * vel(qn, 1, d) * vel(qn, 1, d)
    w.ag = qn.mg / rhog_relax
    w.Eg = qn.mg * (eos_eint(rhog_relax, Prelax, eg) + eking)
    w.El = qn.ml * (eos_eint(rhol_relax, Prelax, el) + ekinl)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dim: int) -> None:
    pressure_relaxation(w, qn, p.eg, p.el, dim)
