# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: thermal conduction flux of each phase (eos_g/l.kappa)

diffusion_flux: adds the flux along x to F (states and gradients rotated: face states ql, qr,
gradients of the primitive variables of the two cells gl0, gl1, gl2, gr0, gr1, gr2 along the
directions); inv_dt: inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim,
                   gr1: Prim, gr2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    agface: float = 0.5 * (ql.ag + qr.ag)
    alface: float = 0.5 * (1.0 - ql.ag + 1.0 - qr.ag)
    dTg_dx: float = 0.5 * (gl0.Tg + gr0.Tg)
    dTl_dx: float = 0.5 * (gl0.Tl + gr0.Tl)
    F.Eg -= agface * eg.kappa * dTg_dx
    F.El -= alface * el.kappa * dTl_dx


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.kappa / (rho_g * eg.Cv * h * h), el.kappa / (rho_l * el.Cv * h * h))
