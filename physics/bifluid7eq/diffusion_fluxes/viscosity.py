# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""viscosity: Newtonian viscous flux of each phase (eos_g/l.mu, eta)

diffusion_flux: adds the flux along x to F (states and gradients rotated: face states ql, qr,
gradients of the primitive variables of the two cells gl0, gl1, gl2, gr0, gr1, gr2 along the
directions); inv_dt: inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, k: int, dvel: int, ddir: int) -> float:
    if ddir == 0:
        return vel(g0, k, dvel)
    if ddir == 1:
        return vel(g1, k, dvel)
    return vel(g2, k, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim, gr1: Prim,
                 gr2: Prim, k: int, a: float, dim: int, F: Cons) -> None:
    """Newtonian viscous flux along x of phase k, weighted by a"""
    div: float = 0
    for d in range(dim):
        div += 0.5 * (grad_v(gl0, gl1, gl2, k, d, d) + grad_v(gr0, gr1, gr2, k, d, d))
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * (0.5 * (grad_v(gl0, gl1, gl2, k, 0, 0) + grad_v(gr0, gr1, gr2, k, 0, 0))) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (0.5 * (grad_v(gl0, gl1, gl2, k, 0, d) + grad_v(gr0, gr1, gr2, k, 0, d))
                       + 0.5 * (grad_v(gl0, gl1, gl2, k, d, 0) + grad_v(gr0, gr1, gr2, k, d, 0)))
    for d in range(dim):
        vface: float = 0.5 * (vel(ql, k, d) + vel(qr, k, d))
        set_mom(F, k, d, mom(F, k, d) - a * tau[d])
        if k == 0:
            F.Eg -= a * tau[d] * vface
        else:
            F.El -= a * tau[d] * vface


@pk.function
def diffusion_flux(p: Params, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim,
                   gr1: Prim, gr2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    agface: float = 0.5 * (ql.ag + qr.ag)
    alface: float = 0.5 * (1.0 - ql.ag + 1.0 - qr.ag)
    viscous_flux(eg.mu, eg.eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, 0, agface, dim, F)
    viscous_flux(el.mu, el.eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, 1, alface, dim, F)


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g2: float = q.mg / q.ag
    rho_l2: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.mu / (rho_g2 * h * h), el.mu / (rho_l2 * h * h))
