# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""viscosity: Newtonian viscous flux of each phase (eos_g/l.mu, eta)

diffusion_flux: adds the flux along x to F (rotated: q the state at the face, the mean of the two
cells; g0, g1, g2 the gradients of the primitive variables at the face along x, y, z, unlimited:
g0 the difference of the two cells, g1 and g2 the mean of their centred differences); inv_dt:
inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, k: int, dvel: int, ddir: int) -> float:
    """derivative of the velocity component dvel of phase k along the direction ddir"""
    if ddir == 0:
        return vel(g0, k, dvel)
    if ddir == 1:
        return vel(g1, k, dvel)
    return vel(g2, k, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, q: Prim, g0: Prim, g1: Prim, g2: Prim, k: int, a: float, dim: int,
                 F: Cons) -> None:
    """Newtonian viscous flux along x of phase k, weighted by a"""
    div: float = 0
    for d in range(dim):
        div += grad_v(g0, g1, g2, k, d, d)
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * grad_v(g0, g1, g2, k, 0, 0) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (grad_v(g0, g1, g2, k, 0, d) + grad_v(g0, g1, g2, k, d, 0))
    for d in range(dim):
        set_mom(F, k, d, mom(F, k, d) - a * tau[d])
        if k == 0:
            F.Eg -= a * tau[d] * vel(q, k, d)
        else:
            F.El -= a * tau[d] * vel(q, k, d)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    viscous_flux(eg.mu, eg.eta, q, g0, g1, g2, 0, q.ag, dim, F)
    viscous_flux(el.mu, el.eta, q, g0, g1, g2, 1, 1.0 - q.ag, dim, F)


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g2: float = q.mg / q.ag
    rho_l2: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.mu / (rho_g2 * h * h), el.mu / (rho_l2 * h * h))
