# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""allregime: all-regime flux (low Mach correction)

riemann: the left (GL) and right (GR) fluxes of a face along x (states rotated: face states qL, qR,
states of the two cells uL, uR), GL and GR are zero at the call."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_allregime(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> float:
    """all-regime flux (conservative part, with the upwind ag times u*); returns u*"""
    rl: float = ql.mg + ql.ml
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.mg + qr.ml
    pr: float = qr.P
    ur: float = qr.vx
    acl: float = rl * soundspeed(ql, p)
    acr: float = rr * soundspeed(qr, p)
    ustar: float = (acl * ul + acr * ur - (pr - pl)) / (acl + acr)
    theta: float = 1.
    if p.lowmach != 0:
        theta = pk.fmin(pk.fabs(ustar) / pk.fmax(acl / rl, acr / rr), 1.)
    pstar: float = ((acr * pl + acl * pr) - acl * acr * (ur - ul) * theta) / (acl + acr)
    qu: Prim = qr
    if ustar > 0:
        qu = ql
    ru: float = qu.mg + qu.ml
    Eu: float = total_energy(qu, p, dim)
    F.mg += qu.mg * ustar
    F.ml += qu.ml * ustar
    F.ag += qu.ag * ustar
    for d in range(dim):
        set_mom(F, d, mom(F, d) + ru * vel(qu, d) * ustar)
    F.mx += pstar
    F.E += Eu * ustar + pstar * ustar
    return ustar


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    F: Cons = zero_cons()
    u: float = flux_allregime(qL, qR, p, dim, F)
    add_cons(GL, F)
    add_cons(GR, F)
    # non-conservative transport of the volume fraction: ag of each cell times u
    GL.ag -= uL.ag * u
    GR.ag -= uR.ag * u
