# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: heat flux of the fluid in the pores, ``-eps kappa grad T``.

``kappa`` is the thermal conductivity ``param.eosFluid.kappa``, ``eps`` the porosity of the face (mean
of the two cells). Inverse stable time step: ``kappa / (m Cv h^2)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eos: Eos = p.eos
    F.emE -= eos.kappa * g0.T * q.eps


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eos: Eos = p.eos
    return eos.kappa / (q.m * eos.Cv * h * h)
