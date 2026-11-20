# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The monofluid model (single phase Euler / Navier-Stokes) written with pykokkos: states,
parameters, equation of state (stiffened gas), conversions, reconstruction of the face states and
treatment of the faces of the domain. The options of the input file are the files of the
directories of the model (initial_conditions/<name>.py, ...), see ../loops.py.

  conservative variables: 0 m, 1 mE, 2 mV_x, 3 mV_y, 4 mV_z (3D)
  primitive variables:    0 m, 1 P, 2 T, 3 V_x, 4 V_y, 5 V_z (3D)
Parameters of the model: Params (make_params), from the named parameters ModelParameters
(params of __init__.py): eosFluid, gravity, K and low Mach correction of the all-regime flux.
"""
import pykokkos as pk


# =============================================================================
# states, parameters and equation of state (stiffened gas)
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


@pk.classtype
class Params:
    def __init__(self, eos: Eos, gravity_x: float, gravity_y: float, gravity_z: float, K: float, lowmach: int):
        self.eos: Eos = eos
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.K: float = K
        self.lowmach: int = lowmach



@pk.function
def make_params(m: ModelParameters) -> Params:
    """the parameters of the model (ModelParameters: params of __init__.py)"""
    eos: Eos = Eos(m.eos_gamma, m.eos_q, m.eos_b, m.eos_pinf, m.eos_Cv, m.eos_mu, m.eos_eta, m.eos_kappa)
    return Params(eos, m.gravity_x, m.gravity_y, m.gravity_z, m.K, m.lowmach)

@pk.function
def gravity(p: Params, d: int) -> float:
    """component d of the gravity"""
    if d == 0:
        return p.gravity_x
    if d == 1:
        return p.gravity_y
    return p.gravity_z


@pk.function
def zero_prim() -> Prim:
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0)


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
def cons_to_prim(w: Cons, p: Params, dim: int) -> Prim:
    r: Prim = Prim(w.m, 0.0, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        v: float = mom(w, d) / w.m
        set_vel(r, d, v)
        ekin += v * v
    ekin *= 0.5
    eint: float = w.E / w.m - ekin
    r.P = eos_pressure(r.m, eint, p.eos)
    r.T = eos_temperature(r.m, eint, p.eos)
    return r


@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
    w: Cons = Cons(q.m, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        set_mom(w, d, vel(q, d) * q.m)
        ekin += 0.5 * vel(q, d) * vel(q, d)
    eint: float = eos_eint(q.m, q.P, p.eos)
    w.E = q.m * (eint + ekin)
    return w


@pk.function
def total_energy(q: Prim, eos: Eos, dim: int) -> float:
    ekin: float = 0.0
    for d in range(dim):
        ekin += 0.5 * q.m * vel(q, d) * vel(q, d)
    return q.m * eos_eint(q.m, q.P, eos) + ekin


# =============================================================================
# arrays
# =============================================================================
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


# =============================================================================
# time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """inverse of the stable time step of the hyperbolic fluxes: sum_d (c + |v_d|) / h"""
    eos: Eos = p.eos
    c: float = eos_soundspeed(q.m, q.P, eos)
    V: float = 0.0
    for d in range(dim):
        V += c + pk.fabs(vel(q, d))
    return V / h


# =============================================================================
# geometry of the problems
# =============================================================================
@pk.function
def dist2(x: float, y: float, z: float, xc: float, yc: float, zc: float, dim: int) -> float:
    """squared distance to the point xc, yc, zc"""
    d2: float = 0.0
    d2 += (x - xc) * (x - xc)
    d2 += (y - yc) * (y - yc)
    if dim == 3:
        d2 += (z - zc) * (z - zc)
    return d2


# =============================================================================
# reconstruction of the face states (MUSCL), rotations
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
def add_slope(q: Prim, S: pk.View3D[pk.double], iOct: int, ics: int, s: int, dim: int) -> None:
    """MUSCL reconstruction: q += s/2 slope"""
    q.m += 0.5 * s * S[iOct][0][ics]
    q.P += 0.5 * s * S[iOct][1][ics]
    q.T += 0.5 * s * S[iOct][2][ics]
    q.vx += 0.5 * s * S[iOct][3][ics]
    q.vy += 0.5 * s * S[iOct][4][ics]
    if dim == 3:
        q.vz += 0.5 * s * S[iOct][5][ics]


@pk.function
def divide_prim(g: Prim, h: float, dim: int) -> None:
    g.m = g.m / h
    g.P = g.P / h
    g.T = g.T / h
    for d in range(dim):
        set_vel(g, d, vel(g, d) / h)


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    """state of the cell at its face of side s (+1: upper, -1: lower): MUSCL reconstruction"""
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        add_slope(q, S, iOct, cell_index(c0, c1, c2, bx + 2, 1, dim), s, dim)
    return q


@pk.function
def gradient(S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, h: float, bx: int, dim: int) -> Prim:
    """gradient along the direction of S of the primitive variables of a cell (per unit length)"""
    g: Prim = load_prim(S, iOct, cell_index(c0, c1, c2, bx + 2, 1, dim), dim)
    divide_prim(g, h, dim)
    return g


# =============================================================================
# walls: face states and gradients at the faces of the domain, kind of treatment (wall_kind of the
# boundary condition): 1 reflect, 2 no-slip, 3 outflow, 4 imposed state, 5 imposed pressure (the
# state of the ghost cell)
# =============================================================================
@pk.function
def reverse_momenta(u: Cons, d: int, dim: int) -> None:
    """reverse the normal momentum (d), or all of them (d < 0)"""
    for k in range(dim):
        if d < 0 or k == d:
            set_mom(u, k, -mom(u, k))


@pk.function
def negate_prim(g: Prim) -> None:
    g.m = -g.m
    g.P = -g.P
    g.T = -g.T
    g.vx = -g.vx
    g.vy = -g.vy
    g.vz = -g.vz


@pk.function
def reverse_velocities(q: Prim, d: int, noslip: int, dim: int) -> None:
    """reverse the normal velocity (d), or all of them (noslip)"""
    for k in range(dim):
        if noslip == 1 or k == d:
            set_vel(q, k, -vel(q, k))


@pk.function
def noslip_gradient(g: Prim, qc: Prim, d: int, upper: int, h: float, dim: int) -> None:
    """gradient of the tangential velocities at a no-slip wall: ghost velocity -u, (u_ghost - u) / dx
    * 2 with the sign of the face"""
    for i in range(dim):
        if i != d:
            if upper == 1:
                set_vel(g, i, 2 * (-vel(qc, i)) / h)
            else:
                set_vel(g, i, -2 * (-vel(qc, i)) / h)


@pk.function
def wall_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    """ghost face state of a face of the domain of normal d: qin, the face state of the inside cell,
    qghost, the state of the ghost cell, qface, the reconstructed face state of the ghost cell (kept
    by the other kinds)"""
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        # reflect, noslip, outflow: the inside face state, velocity reversed
        q = qin
        if kind != 3:
            noslip: int = 0
            if kind == 2:
                noslip = 1
            reverse_velocities(q, d, noslip, dim)
    elif kind == 4 or kind == 5:
        q = qghost
    return q


@pk.function
def wall_gradient(kind: int, d: int, gd: int, upper: int, h: float, gin: Prim, qc: Prim, dim: int) -> Prim:
    """ghost gradient along gd of a face of normal d"""
    g: Prim = gin
    if kind == 4:
        g = zero_prim()
    if kind != 1 and kind != 2 and kind != 3:
        return g
    if gd == d:
        negate_prim(g)
    if kind == 3:
        return g
    # reversed velocity components: normal one (and tangential ones for no-slip)
    noslip: int = 0
    if kind == 2:
        noslip = 1
    reverse_velocities(g, d, noslip, dim)
    if kind == 2 and gd == d:
        noslip_gradient(g, qc, d, upper, h, dim)
    return g


# =============================================================================
# fluxes of a face, derived output fields
# =============================================================================
@pk.function
def derived_field(k: int, u: Cons, q: Prim, p: Params, dim: int) -> float:
    """the derived output fields (variables of __init__.py): none"""
    return 0.0


@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    F.m += D.m
    F.E += D.E
    F.mx += D.mx
    F.my += D.my
    F.mz += D.mz


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    A[iOct][0][f] = F.m * dtdx
    A[iOct][1][f] = F.E * dtdx
    A[iOct][2][f] = F.mx * dtdx
    A[iOct][3][f] = F.my * dtdx
    if dim == 3:
        A[iOct][4][f] = F.mz * dtdx


# =============================================================================
# refinement: relative jump of a scalar
# =============================================================================
@pk.function
def scalar_gradient(qi: float, qj: float) -> float:
    """relative jump of a scalar between two neighbor cells, in [0, 1]"""
    mx: float = pk.fmax(pk.fabs(qi), pk.fabs(qj))
    if mx < 0.001:
        return 0.0
    mx = pk.fabs(qi - qj) / mx
    return pk.fmax(pk.fmin(mx, 1.0), 0.0)
