# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""viscosity: Newtonian viscous flux of the mixture (eos_g/l.mu, eta)

diffusion_flux: adds the flux along x to F (states and gradients rotated: face states ql, qr,
gradients of the primitive variables of the two cells gl0, gl1, gl2, gr0, gr1, gr2 along the
directions); inv_dt: inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, dvel: int, ddir: int) -> float:
    if ddir == 0:
        return vel(g0, dvel)
    if ddir == 1:
        return vel(g1, dvel)
    return vel(g2, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim, gr1: Prim,
                 gr2: Prim, dim: int, F: Cons) -> None:
    """Newtonian viscous flux along x"""
    div: float = 0
    for d in range(dim):
        div += 0.5 * (grad_v(gl0, gl1, gl2, d, d) + grad_v(gr0, gr1, gr2, d, d))
    # tau_xx = 2 mu du/dx + eta div(V), tau_xd = mu (du/dd + dvd/dx)
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * (0.5 * (grad_v(gl0, gl1, gl2, 0, 0) + grad_v(gr0, gr1, gr2, 0, 0))) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (0.5 * (grad_v(gl0, gl1, gl2, 0, d) + grad_v(gr0, gr1, gr2, 0, d))
                       + 0.5 * (grad_v(gl0, gl1, gl2, d, 0) + grad_v(gr0, gr1, gr2, d, 0)))
    for d in range(dim):
        vface: float = 0.5 * (vel(ql, d) + vel(qr, d))
        set_mom(F, d, mom(F, d) - 1.0 * tau[d])
        F.E -= 1.0 * tau[d] * vface


@pk.function
def diffusion_flux(p: Params, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim,
                   gr1: Prim, gr2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    mu: float = 0.5 * (mix(ql, eg.mu, el.mu) + mix(qr, eg.mu, el.mu))
    eta: float = 0.5 * (mix(ql, eg.eta, el.eta) + mix(qr, eg.eta, el.eta))
    viscous_flux(mu, eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, dim, F)


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    mu: float = q.ag * eg.mu + (1.0 - q.ag) * el.mu
    return mu / ((q.mg + q.ml) * h * h)
