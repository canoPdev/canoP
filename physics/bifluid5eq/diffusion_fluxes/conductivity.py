# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: thermal conduction flux of the mixture (eos_g/l.kappa)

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
    kappa: float = 0.5 * (mix(ql, eg.kappa, el.kappa) + mix(qr, eg.kappa, el.kappa))
    dT_dx: float = 0.5 * (gl0.T + gr0.T)
    F.E -= kappa * dT_dx


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    kappa: float = q.ag * eg.kappa + (1.0 - q.ag) * el.kappa
    yg: float = q.mg / (q.mg + q.ml)
    Cv: float = yg * eg.Cv + (1.0 - yg) * el.Cv
    return kappa / ((q.mg + q.ml) * Cv * h * h)
