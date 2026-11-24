# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: thermal conduction flux (eosFluid.kappa)

diffusion_flux: adds the flux along x to F (rotated: q the state at the face, the mean of the two
cells; g0, g1, g2 the gradients of the primitive variables at the face along x, y, z, unlimited:
g0 the difference of the two cells, g1 and g2 the mean of their centred differences); inv_dt:
inverse of its stable time step."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eos: Eos = p.eos
    F.E -= eos.kappa * g0.T


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eos: Eos = p.eos
    return eos.kappa / (q.m * eos.Cv * h * h)
