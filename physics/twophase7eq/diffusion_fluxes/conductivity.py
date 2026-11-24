# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: thermal conduction flux of each phase (eos_g/l.kappa)

diffusion_flux: adds the flux along x to F (rotated: q the state at the face, the mean of the two
cells; g0, g1, g2 the gradients of the primitive variables at the face along x, y, z, unlimited:
g0 the difference of the two cells, g1 and g2 the mean of their centred differences); inv_dt:
inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    F.Eg -= q.ag * eg.kappa * g0.Tg
    F.El -= (1.0 - q.ag) * el.kappa * g0.Tl


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.kappa / (rho_g * eg.Cv * h * h), el.kappa / (rho_l * el.Cv * h * h))
