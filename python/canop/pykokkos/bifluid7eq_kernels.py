# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernels of the 7 equations model (Baer-Nunziato: two phases, each with its velocity and
pressure) written with pykokkos.

Port of src/models/Bifluid7eq.h, src/models/Eos.h (stiffened gas of each phase),
src/init/Bifluid7eqProblems.h, src/init/BoundaryConditions.h and of the kernels of src/scheme, with
the same operations in the same order. pykokkos compiles a kernel with the functions and classes of
its file: the equations of state and the states are written here.

Arrays given by canoP: [octant][variable][cell], cell = i + n (j + n k), see monofluid_kernels.py.
  conservative variables: 0 mg, 1.. mgVg (dim), 1 + dim mgEg, 2 + dim ml, 3 + dim.. mlVl (dim),
                          3 + 2 dim mlEl, 4 + 2 dim ag
  primitive variables:    0 mg, 1.. Vg (dim), 1 + dim Pg, 2 + dim Tg, 3 + dim ml, 4 + dim.. Vl (dim),
                          4 + 2 dim Pl, 5 + 2 dim Tl, 6 + 2 dim ag
Parameters (par): 0-7 eos_g (gamma, q, b, pinf, Cv, mu, eta, kappa), 8-15 eos_l, 16-18 gravity.
Domain: 0-2 xmin, 3-5 length. The interface terms (interface_mode: closure of the interface velocity
and pressure) make the left and right fluxes of a face differ.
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
    def __init__(self, mg: float, vgx: float, vgy: float, vgz: float, Pg: float, Tg: float, ml: float, vlx: float,
                 vly: float, vlz: float, Pl: float, Tl: float, ag: float):
        self.mg: float = mg
        self.vgx: float = vgx
        self.vgy: float = vgy
        self.vgz: float = vgz
        self.Pg: float = Pg
        self.Tg: float = Tg
        self.ml: float = ml
        self.vlx: float = vlx
        self.vly: float = vly
        self.vlz: float = vlz
        self.Pl: float = Pl
        self.Tl: float = Tl
        self.ag: float = ag


@pk.classtype
class Cons:
    def __init__(self, mg: float, mgx: float, mgy: float, mgz: float, Eg: float, ml: float, mlx: float, mly: float,
                 mlz: float, El: float, ag: float):
        self.mg: float = mg
        self.mgx: float = mgx
        self.mgy: float = mgy
        self.mgz: float = mgz
        self.Eg: float = Eg
        self.ml: float = ml
        self.mlx: float = mlx
        self.mly: float = mly
        self.mlz: float = mlz
        self.El: float = El
        self.ag: float = ag


@pk.function
def zero_prim() -> Prim:
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def make_eos(par: pk.View1D[pk.double], k: int) -> Eos:
    return Eos(par[k], par[k + 1], par[k + 2], par[k + 3], par[k + 4], par[k + 5], par[k + 6], par[k + 7])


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


# ---- components of the velocities (k = 0 gas, 1 liquid) and of the momenta
@pk.function
def vel(q: Prim, k: int, d: int) -> float:
    if k == 0:
        if d == 0:
            return q.vgx
        if d == 1:
            return q.vgy
        return q.vgz
    if d == 0:
        return q.vlx
    if d == 1:
        return q.vly
    return q.vlz


@pk.function
def set_vel(q: Prim, k: int, d: int, v: float) -> None:
    if k == 0:
        if d == 0:
            q.vgx = v
        elif d == 1:
            q.vgy = v
        else:
            q.vgz = v
    else:
        if d == 0:
            q.vlx = v
        elif d == 1:
            q.vly = v
        else:
            q.vlz = v


@pk.function
def mom(u: Cons, k: int, d: int) -> float:
    if k == 0:
        if d == 0:
            return u.mgx
        if d == 1:
            return u.mgy
        return u.mgz
    if d == 0:
        return u.mlx
    if d == 1:
        return u.mly
    return u.mlz


@pk.function
def set_mom(u: Cons, k: int, d: int, v: float) -> None:
    if k == 0:
        if d == 0:
            u.mgx = v
        elif d == 1:
            u.mgy = v
        else:
            u.mgz = v
    else:
        if d == 0:
            u.mlx = v
        elif d == 1:
            u.mly = v
        else:
            u.mlz = v


@pk.function
def cons_to_prim(c: Cons, eg: Eos, el: Eos, dim: int) -> Prim:
    ekin_g: float = 0.0
    ekin_l: float = 0.0
    q: Prim = zero_prim()
    q.mg = c.mg
    q.ml = c.ml
    q.ag = c.ag
    for d in range(dim):
        vg: float = mom(c, 0, d) / c.mg
        vl: float = mom(c, 1, d) / c.ml
        set_vel(q, 0, d, vg)
        set_vel(q, 1, d, vl)
        ekin_g += vg * vg
        ekin_l += vl * vl
    eint_g: float = c.Eg / c.mg - 0.5 * ekin_g
    eint_l: float = c.El / c.ml - 0.5 * ekin_l
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    q.Pg = eos_pressure(rho_g, eint_g, eg)
    q.Pl = eos_pressure(rho_l, eint_l, el)
    q.Tg = eos_temperature(rho_g, eint_g, eg)
    q.Tl = eos_temperature(rho_l, eint_l, el)
    return q


@pk.function
def prim_to_cons(q: Prim, eg: Eos, el: Eos, dim: int) -> Cons:
    ekin_g: float = 0.0
    ekin_l: float = 0.0
    c: Cons = zero_cons()
    c.mg = q.mg
    c.ml = q.ml
    c.ag = q.ag
    for d in range(dim):
        set_mom(c, 0, d, vel(q, 0, d) * q.mg)
        set_mom(c, 1, d, vel(q, 1, d) * q.ml)
        ekin_g += 0.5 * vel(q, 0, d) * vel(q, 0, d)
        ekin_l += 0.5 * vel(q, 1, d) * vel(q, 1, d)
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    c.Eg = q.mg * (eos_eint(rho_g, q.Pg, eg) + ekin_g)
    c.El = q.ml * (eos_eint(rho_l, q.Pl, el) + ekin_l)
    return c


@pk.function
def interface_pressure(u: Cons, eg: Eos, el: Eos, mode: int, dim: int) -> float:
    eken1: float = 0.0
    eken2: float = 0.0
    for d in range(dim):
        eken1 += mom(u, 0, d) * mom(u, 0, d) / (u.mg * u.mg)
        eken2 += mom(u, 1, d) * mom(u, 1, d) / (u.ml * u.ml)
    p1: float = eos_pressure(u.mg / u.ag, u.Eg / u.mg - 0.5 * eken1, eg)
    p2: float = eos_pressure(u.ml / (1.0 - u.ag), u.El / u.ml - 0.5 * eken2, el)
    if mode == 1:
        return p2
    if mode == 2:
        return p1
    if mode == 3 or mode == 4:
        return u.ag * p1 + (1 - u.ag) * p2
    return (p1 + p2) / 2


@pk.function
def interface_velocity(u: Cons, mode: int) -> float:
    """interface velocity along x (states rotated)"""
    u1: float = u.mgx / u.mg
    u2: float = u.mlx / u.ml
    if mode == 1:
        return u1
    if mode == 2:
        return u2
    if mode == 3:
        return (u.mg * u1 + u.ml * u2) / (u.mg + u.ml)
    if mode == 4:
        return u.ag * u1 + (1.0 - u.ag) * u2
    return (u1 + u2) / 2


# ---- arrays (the indices depend on the dimension)
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    c: Cons = zero_cons()
    c.mg = A[iOct][0][ic]
    c.Eg = A[iOct][1 + dim][ic]
    c.ml = A[iOct][2 + dim][ic]
    c.El = A[iOct][3 + 2 * dim][ic]
    c.ag = A[iOct][4 + 2 * dim][ic]
    for d in range(dim):
        set_mom(c, 0, d, A[iOct][1 + d][ic])
        set_mom(c, 1, d, A[iOct][3 + dim + d][ic])
    return c


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, c: Cons) -> None:
    A[iOct][0][ic] = c.mg
    A[iOct][1 + dim][ic] = c.Eg
    A[iOct][2 + dim][ic] = c.ml
    A[iOct][3 + 2 * dim][ic] = c.El
    A[iOct][4 + 2 * dim][ic] = c.ag
    for d in range(dim):
        A[iOct][1 + d][ic] = mom(c, 0, d)
        A[iOct][3 + dim + d][ic] = mom(c, 1, d)


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    q: Prim = zero_prim()
    q.mg = A[iOct][0][ic]
    q.Pg = A[iOct][1 + dim][ic]
    q.Tg = A[iOct][2 + dim][ic]
    q.ml = A[iOct][3 + dim][ic]
    q.Pl = A[iOct][4 + 2 * dim][ic]
    q.Tl = A[iOct][5 + 2 * dim][ic]
    q.ag = A[iOct][6 + 2 * dim][ic]
    for d in range(dim):
        set_vel(q, 0, d, A[iOct][1 + d][ic])
        set_vel(q, 1, d, A[iOct][4 + dim + d][ic])
    return q


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    A[iOct][0][ic] = q.mg
    A[iOct][1 + dim][ic] = q.Pg
    A[iOct][2 + dim][ic] = q.Tg
    A[iOct][3 + dim][ic] = q.ml
    A[iOct][4 + 2 * dim][ic] = q.Pl
    A[iOct][5 + 2 * dim][ic] = q.Tl
    A[iOct][6 + 2 * dim][ic] = q.ag
    for d in range(dim):
        A[iOct][1 + d][ic] = vel(q, 0, d)
        A[iOct][4 + dim + d][ic] = vel(q, 1, d)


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
# primitive variables, time step, sources, relaxations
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
        cg: float = eos_soundspeed(q.mg / q.ag, q.Pg, eg)
        cl: float = eos_soundspeed(q.ml / (1.0 - q.ag), q.Pl, el)
        Vg: float = 0.0
        Vl: float = 0.0
        for d in range(dim):
            Vg += cg + pk.fabs(vel(q, 0, d))
            Vl += cl + pk.fabs(vel(q, 1, d))
        invdt = pk.fmax(invdt, pk.fmax(Vg / h, Vl / h))
    if conductivity != 0:
        rho_g: float = q.mg / q.ag
        rho_l: float = q.ml / (1.0 - q.ag)
        invdt = pk.fmax(invdt, pk.fmax(eg.kappa / (rho_g * eg.Cv * h * h), el.kappa / (rho_l * el.Cv * h * h)))
    if viscosity != 0:
        rho_g2: float = q.mg / q.ag
        rho_l2: float = q.ml / (1.0 - q.ag)
        invdt = pk.fmax(invdt, pk.fmax(eg.mu / (rho_g2 * h * h), el.mu / (rho_l2 * h * h)))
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
    for d in range(dim):
        g: float = par[16 + d]
        set_mom(w, 0, d, mom(w, 0, d) + g * q.mg * dt)
        set_mom(w, 1, d, mom(w, 1, d) + g * q.ml * dt)
        w.Eg += g * q.mg * vel(q, 0, d) * dt
        w.El += g * q.ml * vel(q, 1, d) * dt
    store_cons(Uout, iOct, ic, dim, w)


@pk.function
def velocity_relaxation(w: Cons, qn: Prim, eg: Eos, el: Eos, dim: int) -> None:
    """instantaneous relaxation towards the mass averaged velocity V: the kinetic energy lost,
    sum_k mk (vk - V)^2 / 2, heats the phases"""
    eking: float = 0.0
    cinetg: float = 0.0
    cinetl: float = 0.0
    Vrelax: List[float] = [0.0, 0.0, 0.0]
    for d in range(dim):
        Vrelax[d] = (qn.mg * vel(qn, 0, d) + qn.ml * vel(qn, 1, d)) / (qn.mg + qn.ml)
        eking += 0.5 * Vrelax[d] * Vrelax[d]
        cinetg += 0.5 * (Vrelax[d] - vel(qn, 0, d)) * (Vrelax[d] - vel(qn, 0, d))
        cinetl += 0.5 * (Vrelax[d] - vel(qn, 1, d)) * (Vrelax[d] - vel(qn, 1, d))
    eintg: float = eos_eint(qn.mg / qn.ag, qn.Pg, eg)
    eintl: float = eos_eint(qn.ml / (1.0 - qn.ag), qn.Pl, el)
    for d in range(dim):
        set_mom(w, 0, d, qn.mg * Vrelax[d])
        set_mom(w, 1, d, qn.ml * Vrelax[d])
    w.Eg = qn.mg * (eintg + cinetg + eking)
    w.El = qn.ml * (eintl + cinetl + eking)


@pk.function
def pressure_relaxation(w: Cons, qn: Prim, eg: Eos, el: Eos, dim: int) -> None:
    """instantaneous relaxation towards a common pressure"""
    ag: float = qn.ag
    al: float = 1.0 - qn.ag
    B: float = (ag - qn.mg * eg.b) / eg.gamma + (al - qn.ml * el.b) / el.gamma
    Ag: float = (qn.Pg + eg.pinf) / eg.gamma * (ag - qn.mg * eg.b) / B
    Al: float = (qn.Pl + el.pinf) / el.gamma * (al - qn.ml * el.b) / B
    dA: float = Al - Ag - (el.pinf - eg.pinf)
    Prelax: float = 0.5 * (Ag + Al - (eg.pinf + el.pinf)) + pk.sqrt(0.25 * dA * dA + Ag * Al)
    rhog_relax: float = 1.0 / (ag / qn.mg + (eg.b - ag / qn.mg) * (1.0 - (qn.Pg + eg.pinf) / (Prelax + eg.pinf))
                               / eg.gamma)
    rhol_relax: float = 1.0 / (al / qn.ml + (el.b - al / qn.ml) * (1.0 - (qn.Pl + el.pinf) / (Prelax + el.pinf))
                               / el.gamma)
    eking: float = 0.0
    ekinl: float = 0.0
    for d in range(dim):
        eking += 0.5 * vel(qn, 0, d) * vel(qn, 0, d)
        ekinl += 0.5 * vel(qn, 1, d) * vel(qn, 1, d)
    w.ag = qn.mg / rhog_relax
    w.Eg = qn.mg * (eos_eint(rhog_relax, Prelax, eg) + eking)
    w.El = qn.ml * (eos_eint(rhol_relax, Prelax, el) + ekinl)


@pk.workunit
def relaxations_kernel(i: int, Unew: pk.View3D[pk.double], par: pk.View1D[pk.double], slot0: int, slot1: int,
                       slot2: int, ncells: int, dim: int) -> None:
    """relaxations of the source slots (2 pressure, 3 velocity), in the order of the slots"""
    iOct: int = i // ncells
    ic: int = i % ncells
    eg: Eos = make_eos(par, 0)
    el: Eos = make_eos(par, 8)
    w: Cons = load_cons(Unew, iOct, ic, dim)
    qn: Prim = cons_to_prim(w, eg, el, dim)
    for s in range(3):
        kind: int = slot0
        if s == 1:
            kind = slot1
        elif s == 2:
            kind = slot2
        if kind == 2 or kind == 3:
            if kind == 2:
                pressure_relaxation(w, qn, eg, el, dim)
            else:
                velocity_relaxation(w, qn, eg, el, dim)
            qn = cons_to_prim(w, eg, el, dim)
    store_cons(Unew, iOct, ic, dim, w)


# =============================================================================
# initial conditions (init/Bifluid7eqProblems.h), parameters ppar read by bifluid7eq.py
# a state in ppar: rhog, rhol, ag, Pg, Pl, Vx, Vy, Vz (the two phases at the same velocity)
# =============================================================================
@pk.function
def state(ppar: pk.View1D[pk.double], k: int, dim: int) -> Prim:
    q: Prim = zero_prim()
    q.ag = ppar[k + 2]
    q.mg = ppar[k] * q.ag
    q.ml = ppar[k + 1] * (1.0 - q.ag)
    q.Pg = ppar[k + 3]
    q.Pl = ppar[k + 4]
    for d in range(dim):
        set_vel(q, 0, d, ppar[k + 5 + d])
        set_vel(q, 1, d, ppar[k + 5 + d])
    return q


@pk.function
def half_mixture(m: float, P: float) -> Prim:
    q: Prim = zero_prim()
    q.ag = 0.5
    q.mg = 0.5 * m
    q.ml = 0.5 * m
    q.Pg = P
    q.Pl = P
    return q


@pk.function
def dist2(x: float, y: float, z: float, ppar: pk.View1D[pk.double], k: int, dim: int) -> float:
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
    q: Prim = zero_prim()
    if problem == 0:
        # riemann_problem: x0, left state, right state
        k: int = 1
        if x >= ppar[0]:
            k = 9
        q = state(ppar, k, dim)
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
        q.vgx = -utheta * pk.sin(theta)
        q.vlx = q.vgx
        q.vgy = utheta * pk.cos(theta)
        q.vly = q.vgy
    elif problem == 3:
        # rayleigh_taylor: m_down, m_up, grav_x, x0, P0, amplitude, mode, width
        m: float = ppar[1]
        if x < ppar[3]:
            m = ppar[0]
        q = half_mixture(m, ppar[4] + m * ppar[2] * (x - ppar[3]))
        zz: float = 0.0
        if dim == 3:
            zz = z
        v: float = (ppar[5] * pk.cos(ppar[6] * 2 * math.pi * y / domain[4])
                    * pk.cos(ppar[6] * 2 * math.pi * zz / domain[5])
                    * pk.exp(-(x - ppar[3]) * (x - ppar[3]) / 2 / ppar[7] / ppar[7]))
        q.vgx = v
        q.vlx = v
    elif problem == 4:
        # poiseuille: m0, P0, gradP
        q = half_mixture(ppar[0], ppar[1] + ppar[2] * x)
    elif problem == 5:
        # conduction: xc (3), radius, m_c, P_c, m_out, P_out
        g: float = pk.exp(-dist2(x, y, z, ppar, 0, dim) / (ppar[3] * ppar[3]))
        q = half_mixture(ppar[6] + ppar[4] * g, ppar[7] + ppar[5] * g)
    elif problem == 6:
        # underwater_explosion: xc (3), radius, y0, up, down, in
        if y < ppar[4]:
            if dist2(x, y, z, ppar, 0, dim) < ppar[3] * ppar[3]:
                q = state(ppar, 21, dim)
            else:
                q = state(ppar, 13, dim)
        else:
            q = state(ppar, 5, dim)
    else:
        # jet: the gas at rest
        q = state(ppar, 0, dim)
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
# bpar: dirichlet states of the 6 faces (mg, ml, ag, Pg, Pl, Vgx, Vgy, Vgz, Vlx, Vly, Vlz) [0, 66),
# P0, gradP of poiseuille [66, 68), jet inlet state (rhog, rhol, ag, Pg, Pl, Vx, Vy, Vz) [68, 76),
# center [76, 79), radius [79] (the face of the jet is an argument of the kernels)
# =============================================================================
@pk.function
def dirichlet_state(bpar: pk.View1D[pk.double], face: int, dim: int) -> Prim:
    k: int = 11 * face
    q: Prim = zero_prim()
    q.mg = bpar[k]
    q.ml = bpar[k + 1]
    q.ag = bpar[k + 2]
    q.Pg = bpar[k + 3]
    q.Pl = bpar[k + 4]
    for d in range(dim):
        set_vel(q, 0, d, bpar[k + 5 + d])
        set_vel(q, 1, d, bpar[k + 8 + d])
    return q


@pk.function
def in_jet(x: float, y: float, z: float, h: float, bpar: pk.View1D[pk.double], dim: int) -> int:
    """cells of the jet inlet: within the radius, or holding the centre of the jet"""
    centre_in_cell: int = 1
    if bpar[76] < x - 0.5 * h or bpar[76] > x + 0.5 * h:
        centre_in_cell = 0
    if bpar[77] < y - 0.5 * h or bpar[77] > y + 0.5 * h:
        centre_in_cell = 0
    d2: float = 0.0
    d2 += (x - bpar[76]) * (x - bpar[76])
    d2 += (y - bpar[77]) * (y - bpar[77])
    if dim == 3:
        if bpar[78] < z - 0.5 * h or bpar[78] > z + 0.5 * h:
            centre_in_cell = 0
        d2 += (z - bpar[78]) * (z - bpar[78])
    if d2 < bpar[79] * bpar[79] or centre_in_cell == 1:
        return 1
    return 0


@pk.function
def reverse_momenta(u: Cons, d: int, dim: int) -> None:
    """reverse the normal momenta (d), or all of them (d < 0), of the two phases"""
    for k in range(2):
        for i in range(dim):
            if d < 0 or i == d:
                set_mom(u, k, i, -mom(u, k, i))


@pk.function
def ghost_state(bc: int, face: int, jet_face: int, xout: float, xa: float, ya: float, za: float, h: float,
                uadj: Cons, umirror: Cons, bpar: pk.View1D[pk.double], eg: Eos, el: Eos, dim: int) -> Cons:
    d: int = face // 2
    u: Cons = umirror
    if bc == 0:
        q: Prim = dirichlet_state(bpar, face, dim)
        u = prim_to_cons(q, eg, el, dim)
    elif bc == 1:
        u = uadj
    elif bc == 3:
        reverse_momenta(u, -1, dim)
    elif bc == 4:
        if face >= 2:
            reverse_momenta(u, -1, dim)
        else:
            q2: Prim = cons_to_prim(uadj, eg, el, dim)
            P: float = bpar[66] + bpar[67] * xout
            q2.Pg = P
            q2.Pl = P
            u = prim_to_cons(q2, eg, el, dim)
    elif bc == 5:
        if face == jet_face and in_jet(xa, ya, za, h, bpar, dim) == 1:
            q3: Prim = state(bpar, 68, dim)
            u = prim_to_cons(q3, eg, el, dim)
        else:
            reverse_momenta(u, d, dim)
    else:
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
# numerical fluxes (Bifluid7eq.h riemann and diffusion, scheme/Fluxes.h, scheme/WallFluxes.h)
# =============================================================================
@pk.function
def rotate_prim(q: Prim, d: int) -> None:
    tg: float = q.vgx
    tl: float = q.vlx
    if d == 1:
        q.vgx = q.vgy
        q.vgy = tg
        q.vlx = q.vly
        q.vly = tl
    elif d == 2:
        q.vgx = q.vgz
        q.vgz = tg
        q.vlx = q.vlz
        q.vlz = tl


@pk.function
def rotate_cons(u: Cons, d: int) -> None:
    tg: float = u.mgx
    tl: float = u.mlx
    if d == 1:
        u.mgx = u.mgy
        u.mgy = tg
        u.mlx = u.mly
        u.mly = tl
    elif d == 2:
        u.mgx = u.mgz
        u.mgz = tg
        u.mlx = u.mlz
        u.mlz = tl


@pk.function
def hll_component(SL: float, SR: float, fl: float, fr: float, ul: float, ur: float) -> float:
    return (SR * fl - SL * fr + SR * SL * (ur - ul)) / (SR - SL)


@pk.function
def flux_hll(ql: Prim, qr: Prim, eg: Eos, el: Eos, dim: int, F: Cons) -> float:
    """HLL flux of the conservative part; returns the volume fraction at the face used by the
    non-conservative interface terms"""
    agl: float = ql.ag
    agr: float = qr.ag
    rgl: float = ql.mg / agl
    rgr: float = qr.mg / agr
    rll: float = ql.ml / (1.0 - agl)
    rlr: float = qr.ml / (1.0 - agr)
    ugl: float = ql.vgx
    ugr: float = qr.vgx
    ull: float = ql.vlx
    ulr: float = qr.vlx
    cgl: float = eos_soundspeed(rgl, ql.Pg, eg)
    cgr: float = eos_soundspeed(rgr, qr.Pg, eg)
    cll: float = eos_soundspeed(rll, ql.Pl, el)
    clr: float = eos_soundspeed(rlr, qr.Pl, el)
    SL: float = pk.fmin(pk.fmin(ugl - cgl, ugr - cgr), pk.fmin(ull - cll, ulr - clr))
    SR: float = pk.fmax(pk.fmax(ugl + cgl, ugr + cgr), pk.fmax(ull + cll, ulr + clr))
    ul: Cons = prim_to_cons(ql, eg, el, dim)
    ur: Cons = prim_to_cons(qr, eg, el, dim)
    fl: Cons = zero_cons()
    fr: Cons = zero_cons()
    fl.mg = ul.mgx
    fr.mg = ur.mgx
    fl.Eg = ugl * (ul.Eg + agl * ql.Pg)
    fr.Eg = ugr * (ur.Eg + agr * qr.Pg)
    fl.ml = ul.mlx
    fr.ml = ur.mlx
    fl.El = ull * (ul.El + (1.0 - agl) * ql.Pl)
    fr.El = ulr * (ur.El + (1.0 - agr) * qr.Pl)
    for d in range(dim):
        set_mom(fl, 0, d, fl.mg * vel(ql, 0, d))
        set_mom(fr, 0, d, fr.mg * vel(qr, 0, d))
        set_mom(fl, 1, d, fl.ml * vel(ql, 1, d))
        set_mom(fr, 1, d, fr.ml * vel(qr, 1, d))
    fl.mgx += ql.Pg * agl
    fr.mgx += qr.Pg * agr
    fl.mlx += ql.Pl * (1.0 - agl)
    fr.mlx += qr.Pl * (1.0 - agr)
    flux: Cons = zero_cons()
    if SL > 0.0 or SR < 0.0:
        if SL > 0.0:
            flux = fl
        else:
            flux = fr
        flux.ag = 0.0
        for d in range(1, dim):
            if flux.mg > 0.0:
                set_mom(flux, 0, d, flux.mg * vel(ql, 0, d))
            else:
                set_mom(flux, 0, d, flux.mg * vel(qr, 0, d))
            if flux.ml > 0.0:
                set_mom(flux, 1, d, flux.ml * vel(ql, 1, d))
            else:
                set_mom(flux, 1, d, flux.ml * vel(qr, 1, d))
    else:
        flux.mg = hll_component(SL, SR, fl.mg, fr.mg, ul.mg, ur.mg)
        flux.Eg = hll_component(SL, SR, fl.Eg, fr.Eg, ul.Eg, ur.Eg)
        flux.ml = hll_component(SL, SR, fl.ml, fr.ml, ul.ml, ur.ml)
        flux.El = hll_component(SL, SR, fl.El, fr.El, ul.El, ur.El)
        flux.ag = hll_component(SL, SR, fl.ag, fr.ag, ul.ag, ur.ag)
        for d in range(dim):
            set_mom(flux, 0, d, hll_component(SL, SR, mom(fl, 0, d), mom(fr, 0, d), mom(ul, 0, d), mom(ur, 0, d)))
            set_mom(flux, 1, d, hll_component(SL, SR, mom(fl, 1, d), mom(fr, 1, d), mom(ul, 1, d), mom(ur, 1, d)))
    F.mg += flux.mg
    F.mgx += flux.mgx
    F.mgy += flux.mgy
    F.mgz += flux.mgz
    F.Eg += flux.Eg
    F.ml += flux.ml
    F.mlx += flux.mlx
    F.mly += flux.mly
    F.mlz += flux.mlz
    F.El += flux.El
    F.ag += flux.ag
    return (SR * agl - SL * agr) / (SR - SL)


@pk.function
def add_interface_terms(F: Cons, u: Cons, alpha: float, eg: Eos, el: Eos, mode: int, dim: int) -> None:
    """non-conservative interface terms of the Baer-Nunziato model seen by a cell of state u
    (rotated), alpha the volume fraction at the face"""
    Ui: float = interface_velocity(u, mode)
    Pi: float = interface_pressure(u, eg, el, mode, dim)
    F.ag += alpha * Ui
    F.mgx -= alpha * Pi
    F.mlx += alpha * Pi
    F.Eg -= alpha * Pi * Ui
    F.El += alpha * Pi * Ui


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, k: int, dvel: int, ddir: int) -> float:
    if ddir == 0:
        return vel(g0, k, dvel)
    if ddir == 1:
        return vel(g1, k, dvel)
    return vel(g2, k, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim, gr1: Prim,
                 gr2: Prim, k: int, a: float, dim: int, F: Cons) -> None:
    """Newtonian viscous flux along x of phase k, weighted by a (Monofluid::viscous_flux)"""
    div: float = 0
    for d in range(dim):
        div += 0.5 * (grad_v(gl0, gl1, gl2, k, d, d) + grad_v(gr0, gr1, gr2, k, d, d))
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * (0.5 * (grad_v(gl0, gl1, gl2, k, 0, 0) + grad_v(gr0, gr1, gr2, k, 0, 0))) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (0.5 * (grad_v(gl0, gl1, gl2, k, 0, d) + grad_v(gr0, gr1, gr2, k, 0, d))
                       + 0.5 * (grad_v(gl0, gl1, gl2, k, d, 0) + grad_v(gr0, gr1, gr2, k, d, 0)))
    for d in range(dim):
        vface: float = 0.5 * (vel(ql, k, d) + vel(qr, k, d))
        set_mom(F, k, d, mom(F, k, d) - a * tau[d])
        if k == 0:
            F.Eg -= a * tau[d] * vface
        else:
            F.El -= a * tau[d] * vface


@pk.function
def diffusion_flux(kind: int, eg: Eos, el: Eos, ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim,
                   gr1: Prim, gr2: Prim, dim: int, F: Cons) -> None:
    """diffusion flux along x (Bifluid7eq::diffusion), gradients rotated: 1 viscosity, 2 conductivity"""
    agface: float = 0.5 * (ql.ag + qr.ag)
    alface: float = 0.5 * (1.0 - ql.ag + 1.0 - qr.ag)
    if kind == 1:
        viscous_flux(eg.mu, eg.eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, 0, agface, dim, F)
        viscous_flux(el.mu, el.eta, ql, qr, gl0, gl1, gl2, gr0, gr1, gr2, 1, alface, dim, F)
    elif kind == 2:
        dTg_dx: float = 0.5 * (gl0.Tg + gr0.Tg)
        dTl_dx: float = 0.5 * (gl0.Tl + gr0.Tl)
        F.Eg -= agface * eg.kappa * dTg_dx
        F.El -= alface * el.kappa * dTl_dx


@pk.function
def add_slope(q: Prim, S: pk.View3D[pk.double], iOct: int, ics: int, s: int, dim: int) -> None:
    """MUSCL reconstruction: q += s/2 slope"""
    q.mg += 0.5 * s * S[iOct][0][ics]
    q.Pg += 0.5 * s * S[iOct][1 + dim][ics]
    q.Tg += 0.5 * s * S[iOct][2 + dim][ics]
    q.ml += 0.5 * s * S[iOct][3 + dim][ics]
    q.Pl += 0.5 * s * S[iOct][4 + 2 * dim][ics]
    q.Tl += 0.5 * s * S[iOct][5 + 2 * dim][ics]
    q.ag += 0.5 * s * S[iOct][6 + 2 * dim][ics]
    for d in range(dim):
        set_vel(q, 0, d, vel(q, 0, d) + 0.5 * s * S[iOct][1 + d][ics])
        set_vel(q, 1, d, vel(q, 1, d) + 0.5 * s * S[iOct][4 + dim + d][ics])


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        add_slope(q, S, iOct, cell_index(c0, c1, c2, bx + 2, 1, dim), s, dim)
    return q


@pk.function
def gradient(S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, h: float, bx: int, dim: int) -> Prim:
    g: Prim = load_prim(S, iOct, cell_index(c0, c1, c2, bx + 2, 1, dim), dim)
    g.mg = g.mg / h
    g.Pg = g.Pg / h
    g.Tg = g.Tg / h
    g.ml = g.ml / h
    g.Pl = g.Pl / h
    g.Tl = g.Tl / h
    g.ag = g.ag / h
    for d in range(dim):
        set_vel(g, 0, d, vel(g, 0, d) / h)
        set_vel(g, 1, d, vel(g, 1, d) / h)
    return g


@pk.function
def ghost_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        q = qin
        if kind != 3:
            for k in range(2):
                for i in range(dim):
                    if kind == 2 or i == d:
                        set_vel(q, k, i, -vel(q, k, i))
    elif kind == 4 or kind == 5:
        q = qghost
    return q


@pk.function
def negate(g: Prim) -> None:
    g.mg = -g.mg
    g.vgx = -g.vgx
    g.vgy = -g.vgy
    g.vgz = -g.vgz
    g.Pg = -g.Pg
    g.Tg = -g.Tg
    g.ml = -g.ml
    g.vlx = -g.vlx
    g.vly = -g.vly
    g.vlz = -g.vlz
    g.Pl = -g.Pl
    g.Tl = -g.Tl
    g.ag = -g.ag


@pk.function
def ghost_gradient(kind: int, d: int, gd: int, upper: int, h: float, gin: Prim, qc: Prim, dim: int) -> Prim:
    g: Prim = gin
    if kind == 4:
        g = zero_prim()
    if kind != 1 and kind != 2 and kind != 3:
        return g
    if gd == d:
        negate(g)
    if kind == 3:
        return g
    for k in range(2):
        for i in range(dim):
            if i == d or kind == 2:
                set_vel(g, k, i, -vel(g, k, i))
        if kind == 2 and gd == d:
            for i in range(dim):
                if i != d:
                    if upper == 1:
                        set_vel(g, k, i, 2 * (-vel(qc, k, i)) / h)
                    else:
                        set_vel(g, k, i, -2 * (-vel(qc, k, i)) / h)
    return g


@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    F.mg += D.mg
    F.mgx += D.mgx
    F.mgy += D.mgy
    F.mgz += D.mgz
    F.Eg += D.Eg
    F.ml += D.ml
    F.mlx += D.mlx
    F.mly += D.mly
    F.mlz += D.mlz
    F.El += D.El
    F.ag += D.ag


@pk.workunit
def fluxes_kernel(i: int, Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], Sx: pk.View3D[pk.double],
                  Sy: pk.View3D[pk.double], Sz: pk.View3D[pk.double], FL: pk.View3D[pk.double],
                  FR: pk.View3D[pk.double], centers: pk.View3D[pk.double], par: pk.View1D[pk.double],
                  bpar: pk.View1D[pk.double], dx: pk.View1D[pk.double], border: pk.View1D[pk.int32],
                  walls: pk.View1D[pk.int32], dr: int, dim: int, bx: int, so2: int, hyperbolic: int,
                  viscosity: int, conductivity: int, mode: int, dt: float) -> None:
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

    qL: Prim = zero_prim()
    qR: Prim = zero_prim()
    if dr == 0:
        qL = face_state(Qg, Sx, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sx, iOct, r0, r1, r2, -1, so2, bx, dim)
    elif dr == 1:
        qL = face_state(Qg, Sy, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sy, iOct, r0, r1, r2, -1, so2, bx, dim)
    else:
        qL = face_state(Qg, Sz, iOct, l0, l1, l2, 1, so2, bx, dim)
        qR = face_state(Qg, Sz, iOct, r0, r1, r2, -1, so2, bx, dim)
    gL0: Prim = zero_prim()
    gL1: Prim = zero_prim()
    gL2: Prim = zero_prim()
    gR0: Prim = zero_prim()
    gR1: Prim = zero_prim()
    gR2: Prim = zero_prim()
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
            i0: int = r0
            i1: int = r1
            i2: int = r2
            if upper == 1:
                i0 = l0
                i1 = l1
                i2 = l2
            if kind == 6:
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
    # states of the two cells (rotated), for the interface terms
    uL: Cons = load_cons(Ug, iOct, cell_index(l0, l1, l2, bx + 4, 2, dim), dim)
    uR: Cons = load_cons(Ug, iOct, cell_index(r0, r1, r2, bx + 4, 2, dim), dim)
    rotate_cons(uL, dr)
    rotate_cons(uR, dr)
    GL: Cons = zero_cons()
    GR: Cons = zero_cons()
    if hyperbolic == 1:
        F: Cons = zero_cons()
        alpha: float = flux_hll(qL, qR, eg, el, dim, F)
        add_cons(GL, F)
        add_cons(GR, F)
        add_interface_terms(GL, uL, alpha, eg, el, mode, dim)
        add_interface_terms(GR, uR, alpha, eg, el, mode, dim)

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
        D: Cons = zero_cons()
        diffusion_flux(conductivity, eg, el, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        diffusion_flux(viscosity, eg, el, qL, qR, gL0, gL1, gL2, gR0, gR1, gR2, dim, D)
        add_cons(GL, D)
        add_cons(GR, D)

    rotate_cons(GL, dr)
    rotate_cons(GR, dr)
    dtdx: float = dt / h
    FL[iOct][0][f] = GL.mg * dtdx
    FL[iOct][1 + dim][f] = GL.Eg * dtdx
    FL[iOct][2 + dim][f] = GL.ml * dtdx
    FL[iOct][3 + 2 * dim][f] = GL.El * dtdx
    FL[iOct][4 + 2 * dim][f] = GL.ag * dtdx
    FR[iOct][0][f] = GR.mg * dtdx
    FR[iOct][1 + dim][f] = GR.Eg * dtdx
    FR[iOct][2 + dim][f] = GR.ml * dtdx
    FR[iOct][3 + 2 * dim][f] = GR.El * dtdx
    FR[iOct][4 + 2 * dim][f] = GR.ag * dtdx
    for d in range(dim):
        FL[iOct][1 + d][f] = mom(GL, 0, d) * dtdx
        FL[iOct][3 + dim + d][f] = mom(GL, 1, d) * dtdx
        FR[iOct][1 + d][f] = mom(GR, 0, d) * dtdx
        FR[iOct][3 + dim + d][f] = mom(GR, 1, d) * dtdx


# =============================================================================
# refinement flags (scheme/RefineFlags.h, Bifluid7eq::refine_indicator)
# criterion: legacy (0 ag, 1 m, 2 mg, 3 ml, 4 mV, 5 mE, 6 any, -1 other), kind (0 cons, 1 prim),
# index, ncomp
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
        IEG: int = 1 + dim
        IML: int = 2 + dim
        IEL: int = 3 + 2 * dim
        IAG: int = 4 + 2 * dim
        ag: float = scalar_gradient(Ug[iOct][IAG][ia], Ug[iOct][IAG][ib])
        m: float = scalar_gradient(Ug[iOct][0][ia] + Ug[iOct][IML][ia], Ug[iOct][0][ib] + Ug[iOct][IML][ib])
        mg: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
        ml: float = scalar_gradient(Ug[iOct][IML][ia], Ug[iOct][IML][ib])
        mE: float = scalar_gradient(Ug[iOct][IEG][ia] + Ug[iOct][IEL][ia], Ug[iOct][IEG][ib] + Ug[iOct][IEL][ib])
        mV: float = 0.0
        for d in range(dim):
            mV = pk.fmax(mV, scalar_gradient(Ug[iOct][1 + d][ia] + Ug[iOct][3 + dim + d][ia],
                                             Ug[iOct][1 + d][ib] + Ug[iOct][3 + dim + d][ib]))
        if legacy == 0:
            return ag
        if legacy == 1:
            return m
        if legacy == 2:
            return mg
        if legacy == 3:
            return ml
        if legacy == 4:
            return mV
        if legacy == 5:
            return mE
        return pk.fmax(pk.fmax(pk.fmax(m, mg), pk.fmax(ml, mV)), pk.fmax(mE, ag))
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
