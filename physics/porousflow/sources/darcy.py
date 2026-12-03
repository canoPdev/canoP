# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""darcy: Darcy-Forchheimer drag of the porous medium, after the gravity.

The gravity (``param.gravity_x``, ``param.gravity_y``, ``param.gravity_z``, zero by default)
adds ``eps m g`` to the momentum and ``eps m g.V`` to the energy, as the source ``gravity``. Then
the drag ``D = -eps^2 mu V / k - eps^3 m C_F |V| V / sqrt(k)`` of the medium of permeability
``k = eps^3 / ((1 - eps)^2 rp_2C)`` (``param.eosFluid.mu``, ``param.eosFluid.rp_2C``) is
integrated exactly over the time step with the coefficients frozen::

    eps m V  <-  eps m V exp(-dt (eps mu / (k m) + eps^2 C_F |V| / sqrt(k)))

with ``C_F = 1.75 eps / sqrt(150 eps^5)``, the speed ``|V|`` of the state at the beginning of the
stage and the density m of the state after the fluxes and the gravity. The energy is unchanged:
the kinetic energy lost heats the fluid. No drag where ``eps = 1`` (infinite permeability).

As in canoP 2.x. With ``simulation.time_order = 2`` the drag is then of first order in time, and a
stiff drag damps a velocity by ``(1 + exp(-2 a dt)) / 2`` per step instead of ``exp(-a dt)``: the
relaxation ``darcy`` (exact solution after the time step) is preferable.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def source(w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None:
    # Gravity
    for d in range(dim):
        set_mom(w, d, mom(w, d) + gravity(p, d) * q.m * dt * q.eps)
    for d in range(dim):
        w.emE += gravity(p, d) * q.m * vel(q, d) * dt * q.eps
    # Darcy-Forchheimer drag, with the density of the updated state
    eos: Eos = p.eos
    qn: Prim = cons_to_prim(w, p, dim)
    ik: float = inv_permeability(q.eps, eos)
    cf: float = forchheimer(q.eps)
    decay: float = pk.exp(-dt * eos.mu * ik * q.eps / qn.m - dt * cf * q.eps * q.eps * speed(q, dim) * pk.sqrt(ik))
    for d in range(dim):
        set_mom(w, d, mom(w, d) * decay)
