# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""allregime: all-regime flux of the porous medium, with optional Darcy and low Mach corrections.

Acoustic solver on the superficial velocity ``v = eps u`` of the face states, with the impedance
``a = K max(mL cL / epsL, mR cR / epsR)`` of the face (``param.K``)::

    v* = (vL + vR) / 2 - (PR - PL) / (2 a)
    P* = (PL + PR) / 2 - theta a (vR - vL) / 2

With ``param.darcy_correction_enabled``, the interface velocity holds the Darcy-Forchheimer drag
over the cell size h, with the face means of the porosity, of the density, of the speed ``|V|`` and
of ``mu / k`` (Kozeny-Carman permeability k, ``param.eosFluid.mu``, ``param.eosFluid.rp_2C``)::

    v*   = a (vL + vR - (PR - PL) / a) / (2 a + (mu / k) h + beta)
    beta = eps h C_F(eps) |V| m sqrt(1 / k)

The low Mach correction (``param.lowmach_correction_enabled``) is
``theta = min(|v*| / max(cL, cR), 1)``, else ``theta = 1``; with the Darcy correction,
``param.lowmach_correction_scheme`` chooses it: 1 that one, 2 the entropy satisfying correction of
Chalons et al. 2014, 3 a semi-discrete acoustic entropy satisfying correction (as in canoP 2.x).

The advected quantities ``m``, ``m V``, ``m E`` are taken from the upwind face state and carried
by v*, so the fluxes are those of ``eps m``, ``eps m V`` and ``eps m E``. The pressure term of the
momentum is the non-conservative product ``eps grad P``: each cell takes ``P*`` times its own
porosity (``uL.eps``, ``uR.eps``), so a fluid at rest at uniform pressure stays at rest across a
jump of porosity. The flux of the porosity is zero.

Differences with canoP 2.x: the speed ``|V|`` of the Darcy correction has its three components in 3D
(two in canoP 2.x), and ``mu / k`` is computed from ``1 / k`` (no division by zero for ``eps = 1``
or ``mu = 0``).
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def lowmach_theta(scheme: int, vstar: float, vl: float, vr: float, pl: float, pr: float, rl: float, rr: float,
                  epsl: float, epsr: float, al: float, ar: float, aface: float, gamma: float) -> float:
    """Return the low Mach correction theta of the Darcy-corrected flux (param.lowmach_correction_scheme)."""
    theta: float = 1.
    if scheme == 2:
        # Entropy satisfying correction (Chalons et al. 2014)
        tau_l: float = epsl * epsl / rl
        tau_ls: float = tau_l + (1.0 / aface) * (vstar - vl)
        p_inter_l: float = pl * pk.pow(tau_l / tau_ls, gamma)
        tau_r: float = epsr * epsr / rr
        tau_rs: float = tau_r + (1.0 / aface) * (vstar - vr)
        p_inter_r: float = pr * pk.pow(tau_r / tau_rs, gamma)
        pistar_base: float = 0.5 * (p_inter_l + p_inter_r) - 0.5 * (vr - vl) * aface
        gradu: float = vr - vl
        alpha_l: float = pk.fabs((pistar_base - p_inter_l) / gradu) * 2.0 / aface
        alpha_r: float = pk.fabs((pistar_base - p_inter_r) / gradu) * 2.0 / aface
        theta = pk.fmax(0.0, pk.fmin(1.0, 1 - pk.fmin(alpha_l, alpha_r)))
    elif scheme == 3:
        # Semi-discrete acoustic entropy satisfying correction
        du: float = (vr - vl) + 1.0e-14
        dp: float = (pr - pl) / aface
        theta_m: float = 0.0
        if du / (du - dp) > 0.0:
            theta_m = dp / du
        theta_p: float = 0.0
        if du / (du + dp) > 0.0:
            theta_p = -dp / du
        theta = pk.fmax(pk.fmin(pk.fmax(theta_m, theta_p), 1.), pk.fabs(vstar) / pk.fmax(al / rl, ar / rr))
    else:
        theta = pk.fmin(pk.fabs(vstar) / pk.fmax(al / rl, ar / rr), 1.)
    return theta


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, h: float, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the fluxes seen by the left (GL) and right (GR) cells."""
    eos: Eos = p.eos
    rl: float = qL.m
    pl: float = qL.P
    vl: float = qL.vx * qL.eps
    epsl: float = qL.eps
    al: float = rl * eos_soundspeed(rl, pl, eos)
    rr: float = qR.m
    pr: float = qR.P
    vr: float = qR.vx * qR.eps
    epsr: float = qR.eps
    ar: float = rr * eos_soundspeed(rr, pr, eos)
    aface: float = p.K * pk.fmax(al / epsl, ar / epsr)

    vstar: float = 0.0
    theta: float = 1.
    if p.darcy_correction != 0:
        # Darcy-Forchheimer drag in the interface velocity
        ikl: float = inv_permeability(epsl, eos)
        ikr: float = inv_permeability(epsr, eos)
        mu_k_face: float = 0.5 * (eos.mu * ikl + eos.mu * ikr)
        eps_face: float = 0.5 * (epsl + epsr)
        cf_face: float = forchheimer(eps_face)
        inv_k_face: float = pk.sqrt(0.5 * (ikl + ikr))
        rho_face: float = 0.5 * (rl + rr)
        uface: float = 0.5 * (speed(qL, dim) + speed(qR, dim))
        beta: float = eps_face * h * cf_face * uface * rho_face * inv_k_face
        vstar = (aface / (2.0 * aface + mu_k_face * h + beta)) * ((vl + vr) - (pr - pl) / aface)
        if p.lowmach != 0:
            theta = lowmach_theta(p.lowmach_scheme, vstar, vl, vr, pl, pr, rl, rr, epsl, epsr, al, ar, aface,
                                  eos.gamma)
    else:
        vstar = 0.5 * (vl + vr) - 0.5 * (pr - pl) / aface
        if p.lowmach != 0:
            theta = pk.fmin(pk.fabs(vstar) / pk.fmax(al / rl, ar / rr), 1.)
    pstar: float = 0.5 * (pl + pr) - 0.5 * (vr - vl) * aface * theta

    # Upwind state, advected by the superficial velocity v*
    qu: Prim = qR
    if vstar > 0:
        qu = qL
    ru: float = qu.m
    Eu: float = total_energy(qu, eos, dim)
    GL.em += ru * vstar
    GR.em += ru * vstar
    for d in range(dim):
        set_mom(GL, d, mom(GL, d) + ru * vel(qu, d) * vstar)
        set_mom(GR, d, mom(GR, d) + ru * vel(qu, d) * vstar)
    # Non-conservative product eps grad P: the porosity of each cell
    GL.emx += pstar * uL.eps
    GR.emx += pstar * uR.eps
    GL.emE += Eu * vstar + pstar * vstar
    GR.emE += Eu * vstar + pstar * vstar
