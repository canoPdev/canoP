# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernels of the 5 equations model (two phases in pressure and velocity equilibrium) written with
pykokkos.

Port of src/models/Bifluid5eq.h, the isobaric mixture of two stiffened gases of src/models/Eos.h,
src/init/Bifluid5eqProblems.h, src/init/BoundaryConditions.h and of the kernels of src/scheme, with
the same operations in the same order. pykokkos compiles a kernel with the functions and classes of
its file: the equations of state and the states are written here.

Arrays given by canoP: [octant][variable][cell], cell = i + n (j + n k), see monofluid_kernels.py.
  conservative variables: 0 mg, 1 ml, 2.. mV (dim), 2 + dim mE, 3 + dim ag
  primitive variables:    0 mg, 1 ml, 2 P, 3 T, 4 ag, 5.. V (dim)
Parameters (par): 0-7 eos_g (gamma, q, b, pinf, Cv, mu, eta, kappa), 8-15 eos_l, 16-18 gravity.
Domain: 0-2 xmin, 3-5 length. The volume fraction is transported in non-conservative form: the
left and right fluxes of a face differ by ag of each cell times the transport velocity.
"""
import math

import pykokkos as pk


# =============================================================================
# states and equations of state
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
    def __init__(self, mg: float, ml: float, P: float, T: float, ag: float, vx: float, vy: float, vz: float):
        self.mg: float = mg
        self.ml: float = ml
        self.P: float = P
        self.T: float = T
        self.ag: float = ag
        self.vx: float = vx
        self.vy: float = vy
        self.vz: float = vz


@pk.classtype
class Cons:
    def __init__(self, mg: float, ml: float, mx: float, my: float, mz: float, E: float, ag: float):
        self.mg: float = mg
        self.ml: float = ml
        self.mx: float = mx
        self.my: float = my
        self.mz: float = mz
        self.E: float = E
        self.ag: float = ag


@pk.function
def make_eos(par: pk.View1D[pk.double], k: int) -> Eos:
    return Eos(par[k], par[k + 1], par[k + 2], par[k + 3], par[k + 4], par[k + 5], par[k + 6], par[k + 7])


@pk.function
def isobaric_pressure(eint: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """pressure of a mixture in pressure equilibrium"""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    rhoq: float = mg * eg.q + ml * el.q
    xsiGammaPinf: float = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf
    return (((mg + ml) * eint - rhoq) - xsiGammaPinf) / xsi


@pk.function
def isobaric_soundspeed(p: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """sound speed of a mixture in pressure equilibrium (Wood-like closure of canoP-legacy)"""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi0rho0cs20: float = eg.gamma * (p + eg.pinf) / (eg.gamma - 1.0)
    xsi1rho1cs21: float = el.gamma * (p + el.pinf) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    cs2: float = (ag * xsi0rho0cs20 + (1.0 - ag) * xsi1rho1cs21) / ((mg + ml) * xsi)
    return pk.sqrt(cs2)


@pk.function
def isobaric_eint(p: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """specific internal energy of a mixture in pressure equilibrium"""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    rhoq: float = mg * eg.q + ml * el.q
    xsiGammaPinf: float = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf
    return (xsi * p + xsiGammaPinf + rhoq) / (mg + ml)


@pk.function
def isothermic_temperature(eint: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """temperature of a mixture in thermal equilibrium"""
    y: float = mg / (mg + ml)
    Cv: float = y * eg.Cv + (1.0 - y) * el.Cv
    qm: float = y * eg.q + (1.0 - y) * el.q
    pinf: float = ag * eg.pinf + (1.0 - ag) * el.pinf
    bpinf: float = y * eg.b * eg.pinf + (1.0 - y) * el.b * el.pinf
    return (eint - qm - pinf / (mg + ml) + bpinf) / Cv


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
def cons_to_prim(c: Cons, eg: Eos, el: Eos, dim: int) -> Prim:
    m: float = c.mg + c.ml
    ekin: float = 0.0
    q: Prim = Prim(c.mg, c.ml, 0.0, 0.0, c.ag, 0.0, 0.0, 0.0)
    for d in range(dim):
        v: float = mom(c, d) / m
        set_vel(q, d, v)
        ekin += v * v
    ekin *= 0.5
    eint: float = c.E / m - ekin
    q.P = isobaric_pressure(eint, q.ag, q.mg, q.ml, eg, el)
    q.T = isothermic_temperature(eint, q.ag, q.mg, q.ml, eg, el)
    return q


@pk.function
def prim_to_cons(q: Prim, eg: Eos, el: Eos, dim: int) -> Cons:
    m: float = q.mg + q.ml
    ekin: float = 0.0
    c: Cons = Cons(q.mg, q.ml, 0.0, 0.0, 0.0, 0.0, q.ag)
    for d in range(dim):
        set_mom(c, d, vel(q, d) * m)
        ekin += 0.5 * vel(q, d) * vel(q, d)
    eint: float = isobaric_eint(q.P, q.ag, q.mg, q.ml, eg, el)
    c.E = m * (eint + ekin)
    return c


@pk.function
def soundspeed(q: Prim, eg: Eos, el: Eos) -> float:
    return isobaric_soundspeed(q.P, q.ag, q.mg, q.ml, eg, el)


@pk.function
def total_energy(q: Prim, eg: Eos, el: Eos, dim: int) -> float:
    r: float = q.mg + q.ml
    ekin: float = 0.0
    for d in range(dim):
        ekin += 0.5 * r * vel(q, d) * vel(q, d)
    return r * isobaric_eint(q.P, q.ag, q.mg, q.ml, eg, el) + ekin


# ---- arrays (the index of mE and ag depends on the dimension)
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    mz: float = 0.0
    if dim == 3:
        mz = A[iOct][4][ic]
    return Cons(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], mz, A[iOct][2 + dim][ic],
                A[iOct][3 + dim][ic])


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, u: Cons) -> None:
    A[iOct][0][ic] = u.mg
    A[iOct][1][ic] = u.ml
    A[iOct][2][ic] = u.mx
    A[iOct][3][ic] = u.my
    if dim == 3:
        A[iOct][4][ic] = u.mz
    A[iOct][2 + dim][ic] = u.E
    A[iOct][3 + dim][ic] = u.ag


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    vz: float = 0.0
    if dim == 3:
        vz = A[iOct][7][ic]
    return Prim(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], A[iOct][4][ic], A[iOct][5][ic],
                A[iOct][6][ic], vz)


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    A[iOct][0][ic] = q.mg
    A[iOct][1][ic] = q.ml
    A[iOct][2][ic] = q.P
    A[iOct][3][ic] = q.T
    A[iOct][4][ic] = q.ag
    A[iOct][5][ic] = q.vx
    A[iOct][6][ic] = q.vy
    if dim == 3:
        A[iOct][7][ic] = q.vz


@pk.function
def cell_index(i: int, j: int, k: int, n: int, g: int, dim: int) -> int:
    """index of cell (i, j, k) of a block of n cells per side, g of them ghost cells on each side"""
    if dim == 3:
        return (i + g) + n * ((j + g) + n * (k + g))
    return (i + g) + n * (j + g)


@pk.function
def bit(mask: int, b: int) -> int:
    p2: int = 1
    for t in range(b):
        p2 = p2 * 2
    return (mask // p2) % 2


# =============================================================================
# primitive variables, time step, sources
# =============================================================================
@pk.workunit
def cons_to_prim_kernel(i: int, U: pk.View3D[pk.double], Q: pk.View3D[pk.double], par: pk.View1D[pk.double],
                        ncells: int, dim: int) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    u: Cons = load_cons(U, iOct, ic, dim)
    q: Prim = cons_to_prim(u, eg, el, dim)
    store_prim(Q, iOct, ic, dim, q)


@pk.workunit
def inv_dt_kernel(i: int, acc: pk.Acc[pk.double], U: pk.View3D[pk.double], dx: pk.View1D[pk.double],
                  par: pk.View1D[pk.double], first: int, ncells: int, dim: int, hyperbolic: int, conductivity: int,
                  viscosity: int) -> None:
    iOct: int = first + i // ncells
    ic: int = i % ncells
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    u: Cons = load_cons(U, iOct, ic, dim)
    q: Prim = cons_to_prim(u, eg, el, dim)
    h: float = dx[iOct]
    invdt: float = -1.0
    if hyperbolic != 0:
        c: float = soundspeed(q, eg, el)
        V: float = 0.0
        for d in range(dim):
            V += c + pk.fabs(vel(q, d))
        invdt = pk.fmax(invdt, V / h)
    if conductivity != 0:
        kappa: float = q.ag * eg.kappa + (1.0 - q.ag) * el.kappa
        yg: float = q.mg / (q.mg + q.ml)
        Cv: float = yg * eg.Cv + (1.0 - yg) * el.Cv
        invdt = pk.fmax(invdt, kappa / ((q.mg + q.ml) * Cv * h * h))
    if viscosity != 0:
        mu: float = q.ag * eg.mu + (1.0 - q.ag) * el.mu
        invdt = pk.fmax(invdt, mu / ((q.mg + q.ml) * h * h))
    if invdt > acc:
        acc = invdt


@pk.workunit
def gravity_kernel(i: int, Uin: pk.View3D[pk.double], Uout: pk.View3D[pk.double], par: pk.View1D[pk.double],
                   ncells: int, dim: int, dt: float) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    uin: Cons = load_cons(Uin, iOct, ic, dim)
    q: Prim = cons_to_prim(uin, eg, el, dim)
    w: Cons = load_cons(Uout, iOct, ic, dim)
    m: float = q.mg + q.ml
    for d in range(dim):
        set_mom(w, d, mom(w, d) + par[16 + d] * m * dt)
        w.E += par[16 + d] * m * vel(q, d) * dt
    store_cons(Uout, iOct, ic, dim, w)


# =============================================================================
# initial conditions (init/Bifluid5eqProblems.h), parameters ppar read by bifluid5eq.py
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
def state(ppar: pk.View1D[pk.double], k: int) -> Prim:
    """state mg, ml, ag, P of ppar[k], at rest"""
    return Prim(ppar[k], ppar[k + 1], ppar[k + 3], 0.0, ppar[k + 2], 0.0, 0.0, 0.0)


@pk.function
def half_mixture(m: float, P: float) -> Prim:
    return Prim(0.5 * m, 0.5 * m, P, 0.0, 0.5, 0.0, 0.0, 0.0)


@pk.function
def initial_state(problem: int, x: float, y: float, z: float, ppar: pk.View1D[pk.double],
                  domain: pk.View1D[pk.double], dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if problem == 0:
        # riemann_problem: x0, left (mg, ml, ag, P, Vx, Vy, Vz), right
        k: int = 1
        if x >= ppar[0]:
            k = 8
        q = state(ppar, k)
        q.vx = ppar[k + 4]
        q.vy = ppar[k + 5]
        if dim == 3:
            q.vz = ppar[k + 6]
    elif problem == 1:
        # blast: xc (3), radius, m_in, P_in, m_out, P_out
        if dist2(x, y, z, ppar, 0, dim) < ppar[3] * ppar[3]:
            q = half_mixture(ppar[4], ppar[5])
        else:
            q = half_mixture(ppar[6], ppar[7])
    elif problem == 2:
        # gresho: xc, yc, m, mach
        dxv: float = x - ppar[0]
        dyv: float = y - ppar[1]
        r: float = pk.sqrt(dxv * dxv + dyv * dyv)
        theta: float = pk.atan2(dyv, dxv)
        utheta: float = gresho_utheta(r)
        q = half_mixture(ppar[2], gresho_pressure(r, ppar[2] / (ppar[3] * ppar[3])))
        q.vx = -utheta * pk.sin(theta)
        q.vy = utheta * pk.cos(theta)
    elif problem == 3:
        # rayleigh_taylor: m_down, m_up, grav_x, x0, P0, amplitude, mode, width
        m: float = ppar[1]
        if x < ppar[3]:
            m = ppar[0]
        q = half_mixture(m, ppar[4] + m * ppar[2] * (x - ppar[3]))
        zz: float = 0.0
        if dim == 3:
            zz = z
        q.vx = (ppar[5] * pk.cos(ppar[6] * 2 * math.pi * y / domain[4])
                * pk.cos(ppar[6] * 2 * math.pi * zz / domain[5])
                * pk.exp(-(x - ppar[3]) * (x - ppar[3]) / 2 / ppar[7] / ppar[7]))
    elif problem == 4:
        # poiseuille: m0, P0, gradP
        q = half_mixture(ppar[0], ppar[1] + ppar[2] * x)
    elif problem == 5:
        # conduction: xc (3), radius, m_c, P_c, m_out, P_out
        g: float = pk.exp(-dist2(x, y, z, ppar, 0, dim) / (ppar[3] * ppar[3]))
        q = half_mixture(ppar[6] + ppar[4] * g, ppar[7] + ppar[5] * g)
    elif problem == 6:
        # underwater_explosion: xc (3), radius, y0, up (mg, ml, ag, P), down, in
        if y < ppar[4]:
            if dist2(x, y, z, ppar, 0, dim) < ppar[3] * ppar[3]:
                q = state(ppar, 13)
            else:
                q = state(ppar, 9)
        else:
            q = state(ppar, 5)
    elif problem == 7:
        # jet: the gas at rest (mg, ml, ag, P)
        q = state(ppar, 0)
    else:
        # square_transport: min (3), max (3), m_in, m_out, P, V (3)
        inside: int = 1
        if x < ppar[0] or x >= ppar[3]:
            inside = 0
        if y < ppar[1] or y >= ppar[4]:
            inside = 0
        if dim == 3:
            if z < ppar[2] or z >= ppar[5]:
                inside = 0
        if inside == 1:
            q = Prim(ppar[6], 0.0, ppar[8], 0.0, 1.0, 0.0, 0.0, 0.0)
        else:
            q = Prim(0.0, ppar[7], ppar[8], 0.0, 0.0, 0.0, 0.0, 0.0)
        q.vx = ppar[9]
        q.vy = ppar[10]
        if dim == 3:
            q.vz = ppar[11]
    return q


@pk.workunit
def initial_condition_kernel(i: int, U: pk.View3D[pk.double], centers: pk.View3D[pk.double],
                             par: pk.View1D[pk.double], ppar: pk.View1D[pk.double], domain: pk.View1D[pk.double],
                             problem: int, ncells: int, dim: int) -> None:
    iOct: int = i // ncells
    ic: int = i % ncells
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    z: float = 0.0
    if dim == 3:
        z = centers[iOct][2][ic]
    q: Prim = initial_state(problem, centers[iOct][0][ic], centers[iOct][1][ic], z, ppar, domain, dim)
    u: Cons = prim_to_cons(q, eg, el, dim)
    store_cons(U, iOct, ic, dim, u)


# =============================================================================
# boundary conditions (init/BoundaryConditions.h)
# bpar: dirichlet states of the 6 faces (mg, ml, ag, P, Vx, Vy, Vz) [0, 42), P0, gradP of poiseuille
# [42, 44), jet inlet state (mg, ml, ag, P, Vx, Vy, Vz) [44, 51), face [51], center [52, 55),
# radius [55] (the face of the jet is an argument of the kernels)
# =============================================================================
@pk.function
def bc_state(bpar: pk.View1D[pk.double], k: int, dim: int) -> Prim:
    q: Prim = Prim(bpar[k], bpar[k + 1], bpar[k + 3], 0.0, bpar[k + 2], bpar[k + 4], bpar[k + 5], 0.0)
    if dim == 3:
        q.vz = bpar[k + 6]
    return q


@pk.function
def in_jet(x: float, y: float, z: float, h: float, bpar: pk.View1D[pk.double], dim: int) -> int:
    """cells of the jet inlet: within the radius, or holding the centre of the jet"""
    centre_in_cell: int = 1
    if bpar[52] < x - 0.5 * h or bpar[52] > x + 0.5 * h:
        centre_in_cell = 0
    if bpar[53] < y - 0.5 * h or bpar[53] > y + 0.5 * h:
        centre_in_cell = 0
    d2: float = 0.0
    d2 += (x - bpar[52]) * (x - bpar[52])
    d2 += (y - bpar[53]) * (y - bpar[53])
    if dim == 3:
        if bpar[54] < z - 0.5 * h or bpar[54] > z + 0.5 * h:
            centre_in_cell = 0
        d2 += (z - bpar[54]) * (z - bpar[54])
    if d2 < bpar[55] * bpar[55] or centre_in_cell == 1:
        return 1
    return 0


@pk.function
def reverse_momenta(u: Cons, d: int, dim: int) -> None:
    """reverse the normal momentum (d), or all of them (d < 0)"""
    for k in range(dim):
        if d < 0 or k == d:
            set_mom(u, k, -mom(u, k))


@pk.function
def ghost_state(bc: int, face: int, jet_face: int, xout: float, xa: float, ya: float, za: float, h: float,
                uadj: Cons, umirror: Cons, bpar: pk.View1D[pk.double], eg: Eos, el: Eos, dim: int) -> Cons:
    d: int = face // 2
    u: Cons = umirror
    if bc == 0:
        # dirichlet
        q: Prim = bc_state(bpar, 7 * face, dim)
        u = prim_to_cons(q, eg, el, dim)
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
            q2: Prim = cons_to_prim(uadj, eg, el, dim)
            q2.P = bpar[42] + bpar[43] * xout
            u = prim_to_cons(q2, eg, el, dim)
    elif bc == 5:
        # jet: the inlet state in the jet, reflective elsewhere
        if face == jet_face and in_jet(xa, ya, za, h, bpar, dim) == 1:
            q3: Prim = bc_state(bpar, 44, dim)
            u = prim_to_cons(q3, eg, el, dim)
        else:
            reverse_momenta(u, d, dim)
    else:
        # reflective
        reverse_momenta(u, d, dim)
    return u


@pk.workunit
def boundary_kernel(i: int, U: pk.View3D[pk.double], centers: pk.View3D[pk.double], dx: pk.View1D[pk.double],
                    bc_in: pk.View1D[pk.int32], bc_faces: pk.View1D[pk.int32], par: pk.View1D[pk.double],
                    bpar: pk.View1D[pk.double], domain: pk.View1D[pk.double], bc: int, jet_face: int, first_out: int,
                    bx: int, dim: int) -> None:
    ncells: int = bx * bx
    if dim == 3:
        ncells = bx * bx * bx
    j: int = i // ncells
    ic: int = i % ncells
    iOct_out: int = first_out + j
    iOct_in: int = bc_in[j]
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    c0: int = ic % bx
    c1: int = (ic // bx) % bx
    c2: int = 0
    if dim == 3:
        c2 = ic // (bx * bx)
    for face in range(2 * dim):
        if bit(bc_faces[j], face) == 1:
            d: int = face // 2
            left: int = 1 - face % 2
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
            za: float = 0.0
            if dim == 3:
                za = centers[iOct_in][2][ica]
            uadj: Cons = load_cons(U, iOct_in, ica, dim)
            umirror: Cons = load_cons(U, iOct_in, icm, dim)
            u: Cons = ghost_state(bc, face, jet_face, xout, centers[iOct_in][0][ica], centers[iOct_in][1][ica], za,
                                  dx[iOct_in], uadj, umirror, bpar, eg, el, dim)
            store_cons(U, iOct_out, ic, dim, u)


# =============================================================================
# numerical fluxes (Bifluid5eq.h riemann and diffusion, scheme/Fluxes.h, scheme/WallFluxes.h)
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
def flux_hllc(ql: Prim, qr: Prim, eg: Eos, el: Eos, dim: int, F: Cons) -> float:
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
    etotl: float = total_energy(ql, eg, el, dim)
    etotr: float = total_energy(qr, eg, el, dim)
    cfastl: float = soundspeed(ql, eg, el)
    cfastr: float = soundspeed(qr, eg, el)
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
def flux_allregime(ql: Prim, qr: Prim, eg: Eos, el: Eos, lowmach: int, dim: int, F: Cons) -> float:
    """all-regime flux (conservative part, with the upwind ag times u*); returns u*"""
    rl: float = ql.mg + ql.ml
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.mg + qr.ml
    pr: float = qr.P
    ur: float = qr.vx
    acl: float = rl * soundspeed(ql, eg, el)
    acr: float = rr * soundspeed(qr, eg, el)
    ustar: float = (acl * ul + acr * ur - (pr - pl)) / (acl + acr)
    theta: float = 1.
    if lowmach != 0:
        theta = pk.fmin(pk.fabs(ustar) / pk.fmax(acl / rl, acr / rr), 1.)
    pstar: float = ((acr * pl + acl * pr) - acl * acr * (ur - ul) * theta) / (acl + acr)
    qu: Prim = qr
    if ustar > 0:
        qu = ql
    ru: float = qu.mg + qu.ml
    Eu: float = total_energy(qu, eg, el, dim)
    F.mg += qu.mg * ustar
    F.ml += qu.ml * ustar
    F.ag += qu.ag * ustar
    for d in range(dim):
        set_mom(F, d, mom(F, d) + ru * vel(qu, d) * ustar)
    F.mx += pstar
    F.E += Eu * ustar + pstar * ustar
    return ustar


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
def mix(q: Prim, vg: float, vl: float) -> float:
    return q.ag * vg + (1.0 - q.ag) * vl


@pk.function
def diffusion_flux(kind: int, eg: Eos, el: Eos, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim,
                   gr1: Prim, gr2: Prim, dim: int, F: Cons) -> None:
    """diffusion flux along x (Bifluid5eq::diffusion), gradients rotated: 1 viscosity, 2 conductivity"""
    if kind == 1:
        mu: float = 0.5 * (mix(ql, eg.mu, el.mu) + mix(qr, eg.mu, el.mu))
        eta: float = 0.5 * (mix(ql, eg.eta, el.eta) + mix(qr, eg.eta, el.eta))
        viscous_flux(mu, eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, dim, F)
    elif kind == 2:
        kappa: float = 0.5 * (mix(ql, eg.kappa, el.kappa) + mix(qr, eg.kappa, el.kappa))
        dT_dx: float = 0.5 * (gl0.T + gr0.T)
        F.E -= kappa * dT_dx


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    """state of the cell at its face of side s (+1: upper, -1: lower): MUSCL reconstruction"""
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        ics: int = cell_index(c0, c1, c2, bx + 2, 1, dim)
        q.mg += 0.5 * s * S[iOct][0][ics]
        q.ml += 0.5 * s * S[iOct][1][ics]
        q.P += 0.5 * s * S[iOct][2][ics]
        q.T += 0.5 * s * S[iOct][3][ics]
        q.ag += 0.5 * s * S[iOct][4][ics]
        q.vx += 0.5 * s * S[iOct][5][ics]
        q.vy += 0.5 * s * S[iOct][6][ics]
        if dim == 3:
            q.vz += 0.5 * s * S[iOct][7][ics]
    return q


@pk.function
def gradient(S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, h: float, bx: int, dim: int) -> Prim:
    """gradient along the direction of S of the primitive variables of a cell (per unit length)"""
    ics: int = cell_index(c0, c1, c2, bx + 2, 1, dim)
    g: Prim = Prim(S[iOct][0][ics] / h, S[iOct][1][ics] / h, S[iOct][2][ics] / h, S[iOct][3][ics] / h,
                   S[iOct][4][ics] / h, S[iOct][5][ics] / h, S[iOct][6][ics] / h, 0.0)
    if dim == 3:
        g.vz = S[iOct][7][ics] / h
    return g


@pk.function
def ghost_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    """ghost face state of a face of the domain of normal d (BoundaryConditions::ghost_face_state)"""
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        q = qin
        if kind != 3:
            for k in range(dim):
                if kind == 2 or k == d:
                    set_vel(q, k, -vel(q, k))
    elif kind == 4 or kind == 5:
        q = qghost
    return q


@pk.function
def negate(g: Prim) -> None:
    g.mg = -g.mg
    g.ml = -g.ml
    g.P = -g.P
    g.T = -g.T
    g.ag = -g.ag
    g.vx = -g.vx
    g.vy = -g.vy
    g.vz = -g.vz


@pk.function
def ghost_gradient(kind: int, d: int, gd: int, upper: int, h: float, gin: Prim, qc: Prim, dim: int) -> Prim:
    """ghost gradient along gd of a face of normal d (BoundaryConditions::ghost_gradients)"""
    g: Prim = gin
    if kind == 4:
        g = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if kind != 1 and kind != 2 and kind != 3:
        return g
    if gd == d:
        negate(g)
    if kind == 3:
        return g
    for i in range(dim):
        if i == d or kind == 2:
            set_vel(g, i, -vel(g, i))
    if kind == 2 and gd == d:
        for i in range(dim):
            if i != d:
                if upper == 1:
                    set_vel(g, i, 2 * (-vel(qc, i)) / h)
                else:
                    set_vel(g, i, -2 * (-vel(qc, i)) / h)
    return g


@pk.workunit
def fluxes_kernel(i: int, Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], Sx: pk.View3D[pk.double],
                  Sy: pk.View3D[pk.double], Sz: pk.View3D[pk.double], FL: pk.View3D[pk.double],
                  FR: pk.View3D[pk.double], centers: pk.View3D[pk.double], par: pk.View1D[pk.double],
                  bpar: pk.View1D[pk.double], dx: pk.View1D[pk.double], border: pk.View1D[pk.int32],
                  walls: pk.View1D[pk.int32], dr: int, dim: int, bx: int, so2: int, hyperbolic: int,
                  viscosity: int, conductivity: int, lowmach: int, dt: float) -> None:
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
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    diffusion: int = viscosity + conductivity

    qL: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    qR: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if dr == 0:
        qL = face_state(Qg, Sx, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sx, iOct, r0, r1, r2, -1, so2, bx, dim)
    elif dr == 1:
        qL = face_state(Qg, Sy, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sy, iOct, r0, r1, r2, -1, so2, bx, dim)
    else:
        qL = face_state(Qg, Sz, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sz, iOct, r0, r1, r2, -1, so2, bx, dim)
    zero: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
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
            # inside cell
            i0: int = r0
            i1: int = r1
            i2: int = r2
            if upper == 1:
                i0 = l0
                i1 = l1
                i2 = l2
            if kind == 6:
                # jet inlet: imposed state in the jet, reflective elsewhere
                ici: int = cell_index(i0, i1, i2, bx, 0, dim)
                zc: float = 0.0
                if dim == 3:
                    zc = centers[iOct][2][ici]
                kind = 1
                if in_jet(centers[iOct][0][ici], centers[iOct][1][ici], zc, h, bpar, dim) == 1:
                    kind = 4
            qc: Prim = load_prim(Qg, iOct, cell_index(i0, i1, i2, bx + 4, 2, dim), dim)
            if upper == 1:
                qghost: Prim = load_prim(Qg, iOct, cell_index(r0, r1, r2, bx + 4, 2, dim), dim)
                qR = ghost_face_state(kind, dr, qL, qghost, qR, dim)
                if diffusion != 0:
                    gR0 = ghost_gradient(kind, dr, 0, 1, h, gL0, qc, dim)
                    gR1 = ghost_gradient(kind, dr, 1, 1, h, gL1, qc, dim)
                    gR2 = ghost_gradient(kind, dr, 2, 1, h, gL2, qc, dim)
            else:
                qghost2: Prim = load_prim(Qg, iOct, cell_index(l0, l1, l2, bx + 4, 2, dim), dim)
                qL = ghost_face_state(kind, dr, qR, qghost2, qL, dim)
                if diffusion != 0:
                    gL0 = ghost_gradient(kind, dr, 0, 0, h, gR0, qc, dim)
                    gL1 = ghost_gradient(kind, dr, 1, 0, h, gR1, qc, dim)
                    gL2 = ghost_gradient(kind, dr, 2, 0, h, gR2, qc, dim)

    rotate_prim(qL, dr)
    rotate_prim(qR, dr)
    # volume fractions of the two cells, for the non-conservative product
    agL: float = Ug[iOct][3 + dim][cell_index(l0, l1, l2, bx + 4, 2, dim)]
    agR: float = Ug[iOct][3 + dim][cell_index(r0, r1, r2, bx + 4, 2, dim)]
    F: Cons = Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    u: float = 0.0
    if hyperbolic == 2:
        u = flux_hllc(qL, qR, eg, el, dim, F)
    elif hyperbolic == 3:
        u = flux_allregime(qL, qR, eg, el, lowmach, dim, F)
    GL: Cons = F
    GR: Cons = F
    GL.ag -= agL * u
    GR.ag -= agR * u

    if diffusion != 0:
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
        D: Cons = Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        diffusion_flux(conductivity, eg, el, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        diffusion_flux(viscosity, eg, el, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        GL.mg += D.mg
        GL.ml += D.ml
        GL.mx += D.mx
        GL.my += D.my
        GL.mz += D.mz
        GL.E += D.E
        GL.ag += D.ag
        GR.mg += D.mg
        GR.ml += D.ml
        GR.mx += D.mx
        GR.my += D.my
        GR.mz += D.mz
        GR.E += D.E
        GR.ag += D.ag

    rotate_cons(GL, dr)
    rotate_cons(GR, dr)
    dtdx: float = dt / h
    FL[iOct][0][f] = GL.mg * dtdx
    FL[iOct][1][f] = GL.ml * dtdx
    FL[iOct][2][f] = GL.mx * dtdx
    FL[iOct][3][f] = GL.my * dtdx
    if dim == 3:
        FL[iOct][4][f] = GL.mz * dtdx
    FL[iOct][2 + dim][f] = GL.E * dtdx
    FL[iOct][3 + dim][f] = GL.ag * dtdx
    FR[iOct][0][f] = GR.mg * dtdx
    FR[iOct][1][f] = GR.ml * dtdx
    FR[iOct][2][f] = GR.mx * dtdx
    FR[iOct][3][f] = GR.my * dtdx
    if dim == 3:
        FR[iOct][4][f] = GR.mz * dtdx
    FR[iOct][2 + dim][f] = GR.E * dtdx
    FR[iOct][3 + dim][f] = GR.ag * dtdx


# =============================================================================
# refinement flags (scheme/RefineFlags.h, Bifluid5eq::refine_indicator)
# criterion: legacy (0 ag, 1 m, 2 mg, 3 ml, 4 mV, 5 mE, 6 any, -1 other), kind (0 cons, 1 prim,
# 2 yg), index, ncomp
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
        ag: float = scalar_gradient(Ug[iOct][3 + dim][ia], Ug[iOct][3 + dim][ib])
        mg: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
        ml: float = scalar_gradient(Ug[iOct][1][ia], Ug[iOct][1][ib])
        mE: float = scalar_gradient(Ug[iOct][2 + dim][ia], Ug[iOct][2 + dim][ib])
        mV: float = 0.0
        for d in range(dim):
            mV = pk.fmax(mV, scalar_gradient(Ug[iOct][2 + d][ia], Ug[iOct][2 + d][ib]))
        if legacy == 0:
            return ag
        if legacy == 1:
            return pk.fmax(mg, ml)
        if legacy == 2:
            return mg
        if legacy == 3:
            return ml
        if legacy == 4:
            return mV
        if legacy == 5:
            return mE
        return pk.fmax(pk.fmax(pk.fmax(mV, mE), pk.fmax(mg, ml)), ag)
    eps: float = 0.0
    for k in range(ncomp):
        if kind == 0:
            eps = pk.fmax(eps, scalar_gradient(Ug[iOct][index + k][ia], Ug[iOct][index + k][ib]))
        elif kind == 1:
            eps = pk.fmax(eps, scalar_gradient(Qg[iOct][index + k][ia], Qg[iOct][index + k][ib]))
        else:
            ya: float = Ug[iOct][0][ia] / (Ug[iOct][0][ia] + Ug[iOct][1][ia])
            yb: float = Ug[iOct][0][ib] / (Ug[iOct][0][ib] + Ug[iOct][1][ib])
            eps = pk.fmax(eps, scalar_gradient(ya, yb))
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
