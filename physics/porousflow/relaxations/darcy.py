# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""darcy: Darcy-Forchheimer drag of the porous medium, solved exactly after the time step.

The drag ``D = -eps^2 mu V / k - eps^3 m C_F |V| V / sqrt(k)`` of the medium of permeability
``k = eps^3 / ((1 - eps)^2 rp_2C)`` (``param.eosFluid.mu``, ``param.eosFluid.rp_2C``) only changes
the momentum: the density m, the porosity and the direction of V stay, and the speed ``s = |V|``
follows ``ds/dt = -a s - b s^2``, with ``a = eps mu / (k m)`` and ``b = eps^2 C_F / sqrt(k)``
(``C_F = 1.75 eps / sqrt(150 eps^5)``). Its exact solution over the time step is::

    V  <-  V exp(-a dt) / (1 + b |V| (1 - exp(-a dt)) / a)

The relaxation is split from the fluxes and sources (first order in time where the drag acts, the
order of ``simulation.time_order`` elsewhere), and exact for any stiffness: a velocity is damped by
``exp(-a dt)``, where the source ``darcy`` integrated at each stage of the Runge-Kutta 2 damps it by
``(1 + exp(-2 a dt)) / 2``. The energy is unchanged: the kinetic energy lost heats the fluid. No drag
where ``eps = 1`` (infinite permeability). Use the source ``gravity`` for the gravity.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def relaxation(w: Cons, qn: Prim, p: Params, dt: float, dim: int) -> None:
    """Damp the momentum of w by the exact solution of the Darcy-Forchheimer drag over dt."""
    eos: Eos = p.eos
    ik: float = inv_permeability(qn.eps, eos)
    a: float = qn.eps * eos.mu * ik / qn.m
    b: float = qn.eps * qn.eps * forchheimer(qn.eps) * pk.sqrt(ik)
    x: float = a * dt
    e: float = pk.exp(-x)
    # (1 - exp(-a dt)) / a, by its series for a small a dt (no cancellation, a = 0 included)
    f: float = dt * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)))
    if x > 1.0e-3:
        f = (1.0 - e) / a
    factor: float = e / (1.0 + b * speed(qn, dim) * f)
    for d in range(dim):
        set_mom(w, d, mom(w, d) * factor)
