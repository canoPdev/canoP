# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernels of the monofluid model (single phase Euler / Navier-Stokes) written with pykokkos.

Port of src/models/Monofluid.h, src/models/Eos.h (stiffened gas), src/init/MonofluidProblems.h,
src/init/BoundaryConditions.h and of the kernels of src/scheme, with the same operations in the same
order. pykokkos compiles a kernel with the functions and classes of its file: the equation of state
and the states are written here.

Arrays given by canoP: [octant][variable][cell], cell = i + n (j + n k), n = bx (blocks), bx + 4
(ghosted blocks Ug, Qg: two ghost cells per side), bx + 2 (slopes, one ghost cell), bx + 1 along the
direction of the faces (fluxes).
  conservative variables: 0 m, 1 mE, 2 mV_x, 3 mV_y, 4 mV_z (3D)
  primitive variables:    0 m, 1 P, 2 T, 3 V_x, 4 V_y, 5 V_z (3D)
Parameters (par): 0 gamma, 1 q, 2 b, 3 pinf, 4 Cv, 5 mu, 6 eta, 7 kappa (eosFluid), 8, 9, 10 gravity,
11 K (all-regime flux), 12 low Mach correction. Domain: 0-2 xmin, 3-5 length.
"""
import math

import pykokkos as pk


# =============================================================================
# states and equation of state
# =============================================================================
@pk.classtype
class Eos:
    def __init__(self, gamma: float, q: float, b: float, pinf: float, Cv: float, mu: float, eta: float, kappa: float):
        self.gamma: float = gamma
        self.q: float = q
        self.b: float = b
        self.pinf: float = pinf
        self.Cv: float = Cv
        self.mu: float = mu
        self.eta: float = eta
        self.kappa: float = kappa


@pk.classtype
class Prim:
    def __init__(self, m: float, P: float, T: float, vx: float, vy: float, vz: float):
        self.m: float = m
        self.P: float = P
        self.T: float = T
        self.vx: float = vx
        self.vy: float = vy
        self.vz: float = vz


@pk.classtype
class Cons:
    def __init__(self, m: float, E: float, mx: float, my: float, mz: float):
        self.m: float = m
        self.E: float = E
        self.mx: float = mx
        self.my: float = my
        self.mz: float = mz


@pk.function
def make_eos(par: pk.View1D[pk.double]) -> Eos:
    return Eos(par[0], par[1], par[2], par[3], par[4], par[5], par[6], par[7])


@pk.function
def eos_pressure(rho: float, eint: float, eos: Eos) -> float:
    return (eos.gamma - 1.0) * (eint - eos.q) / (1.0 / rho - eos.b) - eos.gamma * eos.pinf


@pk.function
def eos_temperature(rho: float, eint: float, eos: Eos) -> float:
    return ((eint - eos.q) - (1.0 / rho - eos.b) * eos.pinf) / eos.Cv


@pk.function
def eos_soundspeed(rho: float, p: float, eos: Eos) -> float:
    return pk.sqrt(eos.gamma / (rho * rho) * (p + eos.pinf) / (1.0 / rho - eos.b))


@pk.function
def eos_eint(rho: float, p: float, eos: Eos) -> float:
    return (p + eos.gamma * eos.pinf) / (eos.gamma - 1.0) * (1.0 / rho - eos.b) + eos.q


@pk.function
def vel(q: Prim, d: int) -> float:
    if d == 0:
        return q.vx
    if d == 1:
        return q.vy
    return q.vz


@pk.function
def set_vel(q: Prim, d: int, v: float) -> None:
    if d == 0:
        q.vx = v
    elif d == 1:
        q.vy = v
    else:
        q.vz = v


@pk.function
def mom(u: Cons, d: int) -> float:
    if d == 0:
        return u.mx
    if d == 1:
        return u.my
    return u.mz


@pk.function
def set_mom(u: Cons, d: int, v: float) -> None:
    if d == 0:
        u.mx = v
    elif d == 1:
        u.my = v
    else:
        u.mz = v


@pk.function
def cons_to_prim(w: Cons, eos: Eos, dim: int) -> Prim:
    r: Prim = Prim(w.m, 0.0, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        v: float = mom(w, d) / w.m
        set_vel(r, d, v)
        ekin += v * v
    ekin *= 0.5
    eint: float = w.E / w.m - ekin
    r.P = eos_pressure(r.m, eint, eos)
    r.T = eos_temperature(r.m, eint, eos)
    return r


@pk.function
def prim_to_cons(q: Prim, eos: Eos, dim: int) -> Cons:
    w: Cons = Cons(q.m, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        set_mom(w, d, vel(q, d) * q.m)
        ekin += 0.5 * vel(q, d) * vel(q, d)
    eint: float = eos_eint(q.m, q.P, eos)
    w.E = q.m * (eint + ekin)
    return w


@pk.function
def total_energy(q: Prim, eos: Eos, dim: int) -> float:
    ekin: float = 0.0
    for d in range(dim):
        ekin += 0.5 * q.m * vel(q, d) * vel(q, d)
    return q.m * eos_eint(q.m, q.P, eos) + ekin


# ---- arrays
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    mz: float = 0.0
    if dim == 3:
        mz = A[iOct][4][ic]
    return Cons(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], mz)


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, u: Cons) -> None:
    A[iOct][0][ic] = u.m
    A[iOct][1][ic] = u.E
    A[iOct][2][ic] = u.mx
    A[iOct][3][ic] = u.my
    if dim == 3:
        A[iOct][4][ic] = u.mz


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    vz: float = 0.0
    if dim == 3:
        vz = A[iOct][5][ic]
    return Prim(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], A[iOct][4][ic], vz)


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    A[iOct][0][ic] = q.m
    A[iOct][1][ic] = q.P
    A[iOct][2][ic] = q.T
    A[iOct][3][ic] = q.vx
    A[iOct][4][ic] = q.vy
    if dim == 3:
        A[iOct][5][ic] = q.vz


@pk.function
def cell_index(i: int, j: int, k: int, n: int, g: int, dim: int) -> int:
    """index of cell (i, j, k) of a block of n cells per side, g of them ghost cells on each side"""
    if dim == 3:
        return (i + g) + n * ((j + g) + n * (k + g))
    return (i + g) + n * (j + g)


@pk.function
def bit(mask: int, b: int) -> int:
    p: int = 1
    for t in range(b):
        p = p * 2
    return (mask // p) % 2


# =============================================================================
# primitive variables, time step, sources
# =============================================================================
@pk.workunit
def cons_to_prim_kernel(i: int, U: pk.View3D[pk.double], Q: pk.View3D[pk.double], par: pk.View1D[pk.double],
                        ncells: int, dim: int) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eos: Eos = make_eos(par)
    # (pykokkos passes the classes by reference: arguments are variables, not temporaries)
    u: Cons = load_cons(U, iOct, ic, dim)
    q: Prim = cons_to_prim(u, eos, dim)
    store_prim(Q, iOct, ic, dim, q)


@pk.workunit
def inv_dt_kernel(i: int, acc: pk.Acc[pk.double], U: pk.View3D[pk.double], dx: pk.View1D[pk.double],
                  par: pk.View1D[pk.double], first: int, ncells: int, dim: int, hyperbolic: int, conductivity: int,
                  viscosity: int) -> None:
    iOct: int = first + i // ncells
    ic: int = i % ncells
    eos: Eos = make_eos(par)
    u: Cons = load_cons(U, iOct, ic, dim)
    q: Prim = cons_to_prim(u, eos, dim)
    h: float = dx[iOct]
    invdt: float = -1.0
    if hyperbolic != 0:
        c: float = eos_soundspeed(q.m, q.P, eos)
        V: float = 0.0
        for d in range(dim):
            V += c + pk.fabs(vel(q, d))
        invdt = pk.fmax(invdt, V / h)
    if conductivity != 0:
        invdt = pk.fmax(invdt, eos.kappa / (q.m * eos.Cv * h * h))
    if viscosity != 0:
        invdt = pk.fmax(invdt, eos.mu / (q.m * h * h))
    if invdt > acc:
        acc = invdt


@pk.workunit
def gravity_kernel(i: int, Uin: pk.View3D[pk.double], Uout: pk.View3D[pk.double], par: pk.View1D[pk.double],
                   ncells: int, dim: int, dt: float) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eos: Eos = make_eos(par)
    uin: Cons = load_cons(Uin, iOct, ic, dim)
    q: Prim = cons_to_prim(uin, eos, dim)
    w: Cons = load_cons(Uout, iOct, ic, dim)
    for d in range(dim):
        set_mom(w, d, mom(w, d) + par[8 + d] * q.m * dt)
        w.E += par[8 + d] * q.m * vel(q, d) * dt
    store_cons(Uout, iOct, ic, dim, w)


# =============================================================================
# initial conditions (init/MonofluidProblems.h), parameters ppar read by monofluid.py
# =============================================================================
@pk.function
def dist2(x: float, y: float, z: float, ppar: pk.View1D[pk.double], k: int, dim: int) -> float:
    """squared distance to the point ppar[k], ppar[k + 1], ppar[k + 2]"""
    d2: float = 0.0
    d2 += (x - ppar[k]) * (x - ppar[k])
    d2 += (y - ppar[k + 1]) * (y - ppar[k + 1])
    if dim == 3:
        d2 += (z - ppar[k + 2]) * (z - ppar[k + 2])
    return d2


@pk.function
def gresho_utheta(r: float) -> float:
    if r < 0.2:
        return 5. * r
    if r < 0.4:
        return 2. - 5. * r
    return 0.


@pk.function
def gresho_pressure(r: float, P0: float) -> float:
    if r < 0.2:
        return P0 + 5. * 5. * r * r / 2.
    if r < 0.4:
        return P0 + 5. * 5. * r * r / 2. + 4. * (1. - 5. * r + pk.log(5. * r))
    return P0 - 2. + pk.log(4. * 4.)


@pk.function
def initial_state(problem: int, x: float, y: float, z: float, ppar: pk.View1D[pk.double],
                  domain: pk.View1D[pk.double], dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if problem == 0:
        # riemann_problem: x0, left (m, P, Vx, Vy, Vz), right (m, P, Vx, Vy, Vz)
        k: int = 1
        if x >= ppar[0]:
            k = 6
        q.m = ppar[k]
        q.P = ppar[k + 1]
        q.vx = ppar[k + 2]
        q.vy = ppar[k + 3]
        if dim == 3:
            q.vz = ppar[k + 4]
    elif problem == 1:
        # blast: xc (3), radius, m_in, P_in, m_out, P_out
        if dist2(x, y, z, ppar, 0, dim) < ppar[3] * ppar[3]:
            q.m = ppar[4]
            q.P = ppar[5]
        else:
            q.m = ppar[6]
            q.P = ppar[7]
    elif problem == 2:
        # gresho: xc, yc, m, mach
        dxv: float = x - ppar[0]
        dyv: float = y - ppar[1]
        r: float = pk.sqrt(dxv * dxv + dyv * dyv)
        theta: float = pk.atan2(dyv, dxv)
        utheta: float = gresho_utheta(r)
        q.m = ppar[2]
        q.P = gresho_pressure(r, ppar[2] / (ppar[3] * ppar[3]))
        q.vx = -utheta * pk.sin(theta)
        q.vy = utheta * pk.cos(theta)
    elif problem == 3:
        # rayleigh_taylor: m_down, m_up, grav_x, x0, P0, amplitude, mode, width
        if x < ppar[3]:
            q.m = ppar[0]
        else:
            q.m = ppar[1]
        zz: float = 0.0
        if dim == 3:
            zz = z
        q.vx = (ppar[5] * pk.cos(ppar[6] * 2 * math.pi * y / domain[4])
                * pk.cos(ppar[6] * 2 * math.pi * zz / domain[5])
                * pk.exp(-(x - ppar[3]) * (x - ppar[3]) / 2 / ppar[7] / ppar[7]))
        q.P = ppar[4] + q.m * ppar[2] * (x - ppar[3])
    elif problem == 4:
        # poiseuille: m0, P0, gradP
        q.m = ppar[0]
        q.P = ppar[1] + ppar[2] * x
    else:
        # conduction: xc (3), radius, m_c, P_c, m_out, P_out
        g: float = pk.exp(-dist2(x, y, z, ppar, 0, dim) / (ppar[3] * ppar[3]))
        q.m = ppar[6] + ppar[4] * g
        q.P = ppar[7] + ppar[5] * g
    return q


@pk.workunit
def initial_condition_kernel(i: int, U: pk.View3D[pk.double], centers: pk.View3D[pk.double],
                             par: pk.View1D[pk.double], ppar: pk.View1D[pk.double], domain: pk.View1D[pk.double],
                             problem: int, ncells: int, dim: int) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eos: Eos = make_eos(par)
    z: float = 0.0
    if dim == 3:
        z = centers[iOct][2][ic]
    q: Prim = initial_state(problem, centers[iOct][0][ic], centers[iOct][1][ic], z, ppar, domain, dim)
    u: Cons = prim_to_cons(q, eos, dim)
    store_cons(U, iOct, ic, dim, u)


# =============================================================================
# boundary conditions: cells of the octants outside the domain (init/BoundaryConditions.h)
# bpar: dirichlet states of the 6 faces (m, P, Vx, Vy, Vz), then P0, gradP of poiseuille
# =============================================================================
@pk.function
def reverse_momenta(u: Cons, d: int, dim: int) -> None:
    """reverse the normal momentum (d), or all of them (d < 0)"""
    for k in range(dim):
        if d < 0 or k == d:
            set_mom(u, k, -mom(u, k))


@pk.function
def ghost_state(bc: int, face: int, xout: float, uadj: Cons, umirror: Cons, bpar: pk.View1D[pk.double], eos: Eos,
                dim: int) -> Cons:
    d: int = face // 2
    u: Cons = umirror
    if bc == 0:
        # dirichlet
        q: Prim = Prim(bpar[5 * face], bpar[5 * face + 1], 0.0, bpar[5 * face + 2], bpar[5 * face + 3], 0.0)
        if dim == 3:
            q.vz = bpar[5 * face + 4]
        u = prim_to_cons(q, eos, dim)
    elif bc == 1:
        # neuman
        u = uadj
    elif bc == 3:
        # noslip
        reverse_momenta(u, -1, dim)
    elif bc == 4:
        # poiseuille: no-slip walls, imposed pressure at the inlet and outlet
        if face >= 2:
            reverse_momenta(u, -1, dim)
        else:
            q2: Prim = cons_to_prim(uadj, eos, dim)
            q2.P = bpar[30] + bpar[31] * xout
            u = prim_to_cons(q2, eos, dim)
    else:
        # reflective
        reverse_momenta(u, d, dim)
    return u


@pk.workunit
def boundary_kernel(i: int, U: pk.View3D[pk.double], centers: pk.View3D[pk.double], bc_in: pk.View1D[pk.int32],
                    bc_faces: pk.View1D[pk.int32], par: pk.View1D[pk.double], bpar: pk.View1D[pk.double],
                    domain: pk.View1D[pk.double], bc: int, first_out: int, bx: int, dim: int) -> None:
    ncells: int = bx * bx
    if dim == 3:
        ncells = bx * bx * bx
    j: int = i // ncells
    ic: int = i % ncells
    iOct_out: int = first_out + j
    iOct_in: int = bc_in[j]
    eos: Eos = make_eos(par)
    c0: int = ic % bx
    c1: int = (ic // bx) % bx
    c2: int = 0
    if dim == 3:
        c2 = ic // (bx * bx)
    for face in range(2 * dim):
        if bit(bc_faces[j], face) == 1:
            d: int = face // 2
            left: int = 1 - face % 2
            # cell of the inside octant mirrored through the face, and adjacent to the face
            m0: int = c0
            m1: int = c1
            m2: int = c2
            a0: int = c0
            a1: int = c1
            a2: int = c2
            adj: int = bx - 1
            if left == 1:
                adj = 0
            if d == 0:
                m0 = bx - 1 - c0
                a0 = adj
            elif d == 1:
                m1 = bx - 1 - c1
                a1 = adj
            else:
                m2 = bx - 1 - c2
                a2 = adj
            icm: int = cell_index(m0, m1, m2, bx, 0, dim)
            ica: int = cell_index(a0, a1, a2, bx, 0, dim)
            xface: float = domain[d] + domain[3 + d]
            if left == 1:
                xface = domain[d]
            xout: float = centers[iOct_in][0][icm]
            if d == 0:
                xout = 2 * xface - xout
            uadj: Cons = load_cons(U, iOct_in, ica, dim)
            umirror: Cons = load_cons(U, iOct_in, icm, dim)
            u: Cons = ghost_state(bc, face, xout, uadj, umirror, bpar, eos, dim)
            store_cons(U, iOct_out, ic, dim, u)


# =============================================================================
# numerical fluxes (Monofluid.h riemann and diffusion, scheme/Fluxes.h, scheme/WallFluxes.h)
# =============================================================================
@pk.function
def rotate_prim(q: Prim, d: int) -> None:
    tmp: float = q.vx
    if d == 1:
        q.vx = q.vy
        q.vy = tmp
    elif d == 2:
        q.vx = q.vz
        q.vz = tmp


@pk.function
def rotate_cons(u: Cons, d: int) -> None:
    tmp: float = u.mx
    if d == 1:
        u.mx = u.my
        u.my = tmp
    elif d == 2:
        u.mx = u.mz
        u.mz = tmp


@pk.function
def flux_hll(ql: Prim, qr: Prim, eos: Eos, dim: int, F: Cons) -> None:
    pl: float = ql.P
    vl: float = ql.vx
    pr: float = qr.P
    vr: float = qr.vx
    cl: float = eos_soundspeed(ql.m, pl, eos)
    cr: float = eos_soundspeed(qr.m, pr, eos)
    SL: float = pk.fmin(pk.fmin(vl, vr) - pk.fmax(cl, cr), 0.0)
    SR: float = pk.fmax(pk.fmax(vl, vr) + pk.fmax(cl, cr), 0.0)
    ul: Cons = prim_to_cons(ql, eos, dim)
    ur: Cons = prim_to_cons(qr, eos, dim)
    fl: Cons = Cons(ul.mx, vl * (ul.E + pl), ul.mx * vl + pl, 0.0, 0.0)
    fr: Cons = Cons(ur.mx, vr * (ur.E + pr), ur.mx * vr + pr, 0.0, 0.0)
    for d in range(1, dim):
        set_mom(fl, d, fl.m * vel(ql, d))
        set_mom(fr, d, fr.m * vel(qr, d))
    F.m += (SR * fl.m - SL * fr.m + SR * SL * (ur.m - ul.m)) / (SR - SL)
    F.E += (SR * fl.E - SL * fr.E + SR * SL * (ur.E - ul.E)) / (SR - SL)
    for d in range(dim):
        set_mom(F, d, mom(F, d) + (SR * mom(fl, d) - SL * mom(fr, d) + SR * SL * (mom(ur, d) - mom(ul, d))) / (SR - SL))


@pk.function
def flux_hllc(ql: Prim, qr: Prim, eos: Eos, dim: int, F: Cons) -> None:
    rl: float = ql.m
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.m
    pr: float = qr.P
    ur: float = qr.vx
    etotl: float = total_energy(ql, eos, dim)
    etotr: float = total_energy(qr, eos, dim)
    cfastl: float = eos_soundspeed(rl, pl, eos)
    cfastr: float = eos_soundspeed(rr, pr, eos)
    SL: float = pk.fmin(ul, ur) - pk.fmax(cfastl, cfastr)
    SR: float = pk.fmax(ul, ur) + pk.fmax(cfastl, cfastr)
    rcl: float = rl * (ul - SL)
    rcr: float = rr * (SR - ur)
    ustar: float = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl)
    ptotstar: float = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl)
    rstarl: float = rl * (SL - ul) / (SL - ustar)
    etotstarl: float = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar)
    rstarr: float = rr * (SR - ur) / (SR - ustar)
    etotstarr: float = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar)
    ro: float = rr
    uo: float = ur
    ptoto: float = pr
    etoto: float = etotr
    if SL > 0.0:
        ro = rl
        uo = ul
        ptoto = pl
        etoto = etotl
    elif ustar > 0.0:
        ro = rstarl
        uo = ustar
        ptoto = ptotstar
        etoto = etotstarl
    elif SR > 0.0:
        ro = rstarr
        uo = ustar
        ptoto = ptotstar
        etoto = etotstarr
    F.m += ro * uo
    F.mx += ro * uo * uo + ptoto
    F.E += (etoto + ptoto) * uo
    for d in range(1, dim):
        if uo > 0.0:
            set_mom(F, d, mom(F, d) + ro * uo * vel(ql, d))
        else:
            set_mom(F, d, mom(F, d) + ro * uo * vel(qr, d))


@pk.function
def flux_allregime(ql: Prim, qr: Prim, eos: Eos, K: float, lowmach: int, dim: int, F: Cons) -> None:
    rl: float = ql.m
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.m
    pr: float = qr.P
    ur: float = qr.vx
    al: float = rl * eos_soundspeed(rl, pl, eos)
    ar: float = rr * eos_soundspeed(rr, pr, eos)
    aface: float = K * pk.fmax(al, ar)
    ustar: float = 0.5 * (ul + ur) - 0.5 * (pr - pl) / aface
    theta: float = 1.
    if lowmach != 0:
        theta = pk.fmin(pk.fabs(ustar) / pk.fmax(al / rl, ar / rr), 1.)
    pstar: float = 0.5 * (pl + pr) - 0.5 * (ur - ul) * aface * theta
    # upwind state
    qu: Prim = qr
    if ustar > 0:
        qu = ql
    ru: float = qu.m
    Eu: float = total_energy(qu, eos, dim)
    F.m += ru * ustar
    for d in range(dim):
        set_mom(F, d, mom(F, d) + ru * vel(qu, d) * ustar)
    F.mx += pstar
    F.E += Eu * ustar + pstar * ustar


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
    """Newtonian viscous flux along x (Monofluid::viscous_flux, a = 1)"""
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
def diffusion_flux(kind: int, eos: Eos, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim, gr1: Prim,
                   gr2: Prim, dim: int, F: Cons) -> None:
    """diffusion flux along x (Monofluid::diffusion), gradients rotated"""
    if kind == 1:
        viscous_flux(eos.mu, eos.eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, dim, F)
    elif kind == 2:
        dT_dx: float = 0.5 * (gl0.T + gr0.T)
        F.E -= eos.kappa * dT_dx


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    """state of the cell at its face of side s (+1: upper, -1: lower): MUSCL reconstruction"""
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        ics: int = cell_index(c0, c1, c2, bx + 2, 1, dim)
        q.m += 0.5 * s * S[iOct][0][ics]
        q.P += 0.5 * s * S[iOct][1][ics]
        q.T += 0.5 * s * S[iOct][2][ics]
        q.vx += 0.5 * s * S[iOct][3][ics]
        q.vy += 0.5 * s * S[iOct][4][ics]
        if dim == 3:
            q.vz += 0.5 * s * S[iOct][5][ics]
    return q


@pk.function
def gradient(S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, h: float, bx: int, dim: int) -> Prim:
    """gradient along the direction of S of the primitive variables of a cell (per unit length)"""
    ics: int = cell_index(c0, c1, c2, bx + 2, 1, dim)
    g: Prim = Prim(S[iOct][0][ics] / h, S[iOct][1][ics] / h, S[iOct][2][ics] / h, S[iOct][3][ics] / h,
                   S[iOct][4][ics] / h, 0.0)
    if dim == 3:
        g.vz = S[iOct][5][ics] / h
    return g


@pk.function
def ghost_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    """ghost face state of a face of the domain of normal d (BoundaryConditions::ghost_face_state):
    qin, the face state of the inside cell, qghost, the state of the ghost cell, qface, the
    reconstructed face state of the ghost cell (kept by the other kinds)"""
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        # reflect, noslip, outflow: the inside face state, velocity reversed
        q = qin
        if kind != 3:
            for k in range(dim):
                if kind == 2 or k == d:
                    set_vel(q, k, -vel(q, k))
    elif kind == 4 or kind == 5:
        q = qghost
    return q


@pk.function
def ghost_gradient(kind: int, d: int, gd: int, upper: int, h: float, gin: Prim, qc: Prim, dim: int) -> Prim:
    """ghost gradient along gd of a face of normal d (BoundaryConditions::ghost_gradients)"""
    g: Prim = gin
    if kind == 4:
        g = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if kind != 1 and kind != 2 and kind != 3:
        return g
    if gd == d:
        g.m = -g.m
        g.P = -g.P
        g.T = -g.T
        g.vx = -g.vx
        g.vy = -g.vy
        g.vz = -g.vz
    if kind == 3:
        return g
    # reversed velocity components: normal one (and tangential ones for no-slip)
    for i in range(dim):
        if i == d or kind == 2:
            set_vel(g, i, -vel(g, i))
    if kind == 2 and gd == d:
        # ghost tangential velocity -u: (u_ghost - u) / dx * 2 with the sign of the face
        for i in range(dim):
            if i != d:
                if upper == 1:
                    set_vel(g, i, 2 * (-vel(qc, i)) / h)
                else:
                    set_vel(g, i, -2 * (-vel(qc, i)) / h)
    return g


@pk.workunit
def fluxes_kernel(i: int, Qg: pk.View3D[pk.double], Sx: pk.View3D[pk.double], Sy: pk.View3D[pk.double],
                  Sz: pk.View3D[pk.double], FL: pk.View3D[pk.double], par: pk.View1D[pk.double],
                  dx: pk.View1D[pk.double], border: pk.View1D[pk.int32], walls: pk.View1D[pk.int32], dr: int, dim: int,
                  bx: int, so2: int, hyperbolic: int, viscosity: int, conductivity: int, K: float, lowmach: int,
                  dt: float) -> None:
    # face between the cells cL = cR - 1 and cR along dr, cR in the box of the faces of the block
    # box of the faces of a block: bx + 1 faces along dr, bx cells along the other directions
    n0: int = bx
    n1: int = bx
    n2: int = bx
    if dr == 0:
        n0 = bx + 1
    elif dr == 1:
        n1 = bx + 1
    else:
        n2 = bx + 1
    nf: int = n0 * n1 * n2
    if dim == 2:
        nf = n0 * n1
    iOct: int = i // nf
    f: int = i % nf
    r0: int = f % n0
    r1: int = (f // n0) % n1
    r2: int = 0
    if dim == 3:
        r2 = f // (n0 * n1)
    l0: int = r0
    l1: int = r1
    l2: int = r2
    rc: int = r0
    if dr == 0:
        l0 = r0 - 1
    elif dr == 1:
        l1 = r1 - 1
        rc = r1
    else:
        l2 = r2 - 1
        rc = r2
    h: float = dx[iOct]
    eos: Eos = make_eos(par)
    diffusion: int = viscosity + conductivity

    qL: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    qR: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if dr == 0:
        qL = face_state(Qg, Sx, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sx, iOct, r0, r1, r2, -1, so2, bx, dim)
    elif dr == 1:
        qL = face_state(Qg, Sy, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sy, iOct, r0, r1, r2, -1, so2, bx, dim)
    else:
        qL = face_state(Qg, Sz, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sz, iOct, r0, r1, r2, -1, so2, bx, dim)
    zero: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gL0: Prim = zero
    gL1: Prim = zero
    gL2: Prim = zero
    gR0: Prim = zero
    gR1: Prim = zero
    gR2: Prim = zero
    if diffusion != 0:
        gL0 = gradient(Sx, iOct, l0, l1, l2, h, bx, dim)
        gR0 = gradient(Sx, iOct, r0, r1, r2, h, bx, dim)
        gL1 = gradient(Sy, iOct, l0, l1, l2, h, bx, dim)
        gR1 = gradient(Sy, iOct, r0, r1, r2, h, bx, dim)
        if dim == 3:
            gL2 = gradient(Sz, iOct, l0, l1, l2, h, bx, dim)
            gR2 = gradient(Sz, iOct, r0, r1, r2, h, bx, dim)

    # faces of the domain: ghost face state and gradients of the boundary condition
    upper: int = -1
    if rc == 0:
        upper = 0
    elif rc == bx:
        upper = 1
    if upper >= 0:
        face: int = 2 * dr + upper
        kind: int = walls[face]
        if kind != 0 and bit(border[iOct], face) == 1:
            if upper == 1:
                qghost: Prim = load_prim(Qg, iOct, cell_index(r0, r1, r2, bx + 4, 2, dim), dim)
                qR = ghost_face_state(kind, dr, qL, qghost, qR, dim)
                if diffusion != 0:
                    qc: Prim = load_prim(Qg, iOct, cell_index(l0, l1, l2, bx + 4, 2, dim), dim)
                    gR0 = ghost_gradient(kind, dr, 0, 1, h, gL0, qc, dim)
                    gR1 = ghost_gradient(kind, dr, 1, 1, h, gL1, qc, dim)
                    gR2 = ghost_gradient(kind, dr, 2, 1, h, gL2, qc, dim)
            else:
                qghost2: Prim = load_prim(Qg, iOct, cell_index(l0, l1, l2, bx + 4, 2, dim), dim)
                qL = ghost_face_state(kind, dr, qR, qghost2, qL, dim)
                if diffusion != 0:
                    qc2: Prim = load_prim(Qg, iOct, cell_index(r0, r1, r2, bx + 4, 2, dim), dim)
                    gL0 = ghost_gradient(kind, dr, 0, 0, h, gR0, qc2, dim)
                    gL1 = ghost_gradient(kind, dr, 1, 0, h, gR1, qc2, dim)
                    gL2 = ghost_gradient(kind, dr, 2, 0, h, gR2, qc2, dim)

    rotate_prim(qL, dr)
    rotate_prim(qR, dr)
    F: Cons = Cons(0.0, 0.0, 0.0, 0.0, 0.0)
    if hyperbolic == 1:
        flux_hll(qL, qR, eos, dim, F)
    elif hyperbolic == 2:
        flux_hllc(qL, qR, eos, dim, F)
    elif hyperbolic == 3:
        flux_allregime(qL, qR, eos, K, lowmach, dim, F)

    if diffusion != 0:
        # gradients rotated: components, then directions
        rotate_prim(gL0, dr)
        rotate_prim(gL1, dr)
        rotate_prim(gL2, dr)
        rotate_prim(gR0, dr)
        rotate_prim(gR1, dr)
        rotate_prim(gR2, dr)
        if dr == 1:
            tl: Prim = gL0
            gL0 = gL1
            gL1 = tl
            tr: Prim = gR0
            gR0 = gR1
            gR1 = tr
        elif dr == 2:
            tl2: Prim = gL0
            gL0 = gL2
            gL2 = tl2
            tr2: Prim = gR0
            gR0 = gR2
            gR2 = tr2
        D: Cons = Cons(0.0, 0.0, 0.0, 0.0, 0.0)
        # same order as canoP-legacy update_flux: the conductivity option, then the viscosity one
        # (each one: 1 viscosity, 2 conductivity)
        diffusion_flux(conductivity, eos, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        diffusion_flux(viscosity, eos, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        F.m += D.m
        F.E += D.E
        F.mx += D.mx
        F.my += D.my
        F.mz += D.mz

    rotate_cons(F, dr)
    dtdx: float = dt / h
    FL[iOct][0][f] = F.m * dtdx
    FL[iOct][1][f] = F.E * dtdx
    FL[iOct][2][f] = F.mx * dtdx
    FL[iOct][3][f] = F.my * dtdx
    if dim == 3:
        FL[iOct][4][f] = F.mz * dtdx


# =============================================================================
# refinement flags (scheme/RefineFlags.h, Monofluid::refine_indicator)
# criterion: legacy (0 m, 1 mV, 2 mE, 3 any, -1 other), kind (0 cons, 1 prim), index, ncomp
# =============================================================================
@pk.function
def scalar_gradient(qi: float, qj: float) -> float:
    mx: float = pk.fmax(pk.fabs(qi), pk.fabs(qj))
    if mx < 0.001:
        return 0.0
    mx = pk.fabs(qi - qj) / mx
    return pk.fmax(pk.fmin(mx, 1.0), 0.0)


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int, legacy: int,
              kind: int, index: int, ncomp: int, dim: int) -> float:
    if legacy >= 0:
        mV: float = 0.0
        for d in range(dim):
            mV = pk.fmax(mV, scalar_gradient(Ug[iOct][2 + d][ia], Ug[iOct][2 + d][ib]))
        m: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
        mE: float = scalar_gradient(Ug[iOct][1][ia], Ug[iOct][1][ib])
        if legacy == 0:
            return m
        if legacy == 1:
            return mV
        if legacy == 2:
            return mE
        return pk.fmax(pk.fmax(mV, mE), m)
    eps: float = 0.0
    for k in range(ncomp):
        if kind == 0:
            eps = pk.fmax(eps, scalar_gradient(Ug[iOct][index + k][ia], Ug[iOct][index + k][ib]))
        else:
            eps = pk.fmax(eps, scalar_gradient(Qg[iOct][index + k][ia], Qg[iOct][index + k][ib]))
    return eps


@pk.workunit
def refine_kernel(iOct: int, Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], flags: pk.View1D[pk.int32],
                  level: pk.View1D[pk.int32], legacy: int, kind: int, index: int, ncomp: int, level_min: int,
                  level_max: int, eps_refine: float, eps_coarsen: float, bx: int, dim: int) -> None:
    n: int = bx + 4
    nz: int = bx
    if dim == 2:
        nz = 1
    eps_max: float = -1.0
    for c2 in range(nz):
        for c1 in range(bx):
            for c0 in range(bx):
                ia: int = cell_index(c0, c1, c2, n, 2, dim)
                for d in range(dim):
                    for s in range(2):
                        sh: int = 2 * s - 1
                        ib: int = ia + sh
                        if d == 1:
                            ib = ia + sh * n
                        elif d == 2:
                            ib = ia + sh * n * n
                        eps_max = pk.fmax(eps_max, indicator(Ug, Qg, iOct, ia, ib, legacy, kind, index, ncomp, dim))
    flag: int = 0
    if level[iOct] > level_min and eps_max < eps_coarsen:
        flag = -1
    elif level[iOct] < level_max and eps_max > eps_refine:
        flag = 1
    flags[iOct] = flag
