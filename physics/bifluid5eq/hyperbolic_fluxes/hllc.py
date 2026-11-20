# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""hllc: HLLC flux

riemann: the left (GL) and right (GR) fluxes of a face along x (states rotated: face states qL, qR,
states of the two cells uL, uR), GL and GR are zero at the call."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_hllc(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> float:
    """HLLC flux (conservative part, with ag* uo); returns the transport velocity uo of the
    non-conservative product"""
    rl: float = ql.mg + ql.ml
    pl: float = ql.P
    ul: float = ql.vx
    al: float = ql.ag
    rr: float = qr.mg + qr.ml
    pr: float = qr.P
    ur: float = qr.vx
    ar: float = qr.ag
    etotl: float = total_energy(ql, p, dim)
    etotr: float = total_energy(qr, p, dim)
    cfastl: float = soundspeed(ql, p)
    cfastr: float = soundspeed(qr, p)
    SL: float = pk.fmin(ul, ur) - pk.fmax(cfastl, cfastr)
    SR: float = pk.fmax(ul, ur) + pk.fmax(cfastl, cfastr)
    rcl: float = rl * (ul - SL)
    rcr: float = rr * (SR - ur)
    ustar: float = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl)
    ptotstar: float = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl)
    fl: float = (SL - ul) / (SL - ustar)
    fr: float = (SR - ur) / (SR - ustar)
    etotstarl: float = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar)
    etotstarr: float = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar)
    mgo: float = qr.mg
    mlo: float = qr.ml
    uo: float = ur
    ago: float = ar
    ptoto: float = pr
    etoto: float = etotr
    if SL > 0.0:
        mgo = ql.mg
        mlo = ql.ml
        uo = ul
        ago = al
        ptoto = pl
        etoto = etotl
    elif ustar > 0.0:
        mgo = ql.mg * fl
        mlo = ql.ml * fl
        uo = ustar
        ago = al
        ptoto = ptotstar
        etoto = etotstarl
    elif SR > 0.0:
        mgo = qr.mg * fr
        mlo = qr.ml * fr
        uo = ustar
        ago = ar
        ptoto = ptotstar
        etoto = etotstarr
    F.mg += mgo * uo
    F.ml += mlo * uo
    F.ag += ago * uo
    F.mx += (mgo + mlo) * uo * uo + ptoto
    F.E += (etoto + ptoto) * uo
    for d in range(1, dim):
        if uo > 0.0:
            set_mom(F, d, mom(F, d) + (mgo + mlo) * uo * vel(ql, d))
        else:
            set_mom(F, d, mom(F, d) + (mgo + mlo) * uo * vel(qr, d))
    return uo


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    F: Cons = zero_cons()
    u: float = flux_hllc(qL, qR, p, dim, F)
    add_cons(GL, F)
    add_cons(GR, F)
    # non-conservative transport of the volume fraction: ag of each cell times u
    GL.ag -= uL.ag * u
    GR.ag -= uR.ag * u
