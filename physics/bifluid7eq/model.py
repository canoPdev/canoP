# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The 7 equations model (Baer-Nunziato: two phases, each with its velocity, pressure and stiffened
gas) written with pykokkos: states, parameters, equations of state, conversions, interface terms,
reconstruction of the face states and treatment of the faces of the domain. The options of the
input file are the files of the directories of the model (initial_conditions/<name>.py, ...), see
../loops.py.

  conservative variables: 0 mg, 1.. mgVg (dim), 1 + dim mgEg, 2 + dim ml, 3 + dim.. mlVl (dim),
                          3 + 2 dim mlEl, 4 + 2 dim ag
  primitive variables:    0 mg, 1.. Vg (dim), 1 + dim Pg, 2 + dim Tg, 3 + dim ml, 4 + dim.. Vl (dim),
                          4 + 2 dim Pl, 5 + 2 dim Tl, 6 + 2 dim ag
Parameters of the model: Params (make_params), from the named parameters ModelParameters
(params of __init__.py): eos_g, eos_l, gravity, interface_mode (closure of the interface velocity
and pressure).
"""
import pykokkos as pk


# =============================================================================
# states, parameters and equations of state (stiffened gas of each phase)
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


@pk.classtype
class Params:
    def __init__(self, eg: Eos, el: Eos, gravity_x: float, gravity_y: float, gravity_z: float, mode: int):
        self.eg: Eos = eg
        self.el: Eos = el
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.mode: int = mode



@pk.function
def make_params(m: ModelParameters) -> Params:
    """the parameters of the model (ModelParameters: params of __init__.py)"""
    eg: Eos = Eos(m.eos_g_gamma, m.eos_g_q, m.eos_g_b, m.eos_g_pinf, m.eos_g_Cv, m.eos_g_mu, m.eos_g_eta, m.eos_g_kappa)
    el: Eos = Eos(m.eos_l_gamma, m.eos_l_q, m.eos_l_b, m.eos_l_pinf, m.eos_l_Cv, m.eos_l_mu, m.eos_l_eta, m.eos_l_kappa)
    return Params(eg, el, m.gravity_x, m.gravity_y, m.gravity_z, m.interface_mode)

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
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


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
def cons_to_prim(c: Cons, p: Params, dim: int) -> Prim:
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
    q.Pg = eos_pressure(rho_g, eint_g, p.eg)
    q.Pl = eos_pressure(rho_l, eint_l, p.el)
    q.Tg = eos_temperature(rho_g, eint_g, p.eg)
    q.Tl = eos_temperature(rho_l, eint_l, p.el)
    return q


@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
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
    c.Eg = q.mg * (eos_eint(rho_g, q.Pg, p.eg) + ekin_g)
    c.El = q.ml * (eos_eint(rho_l, q.Pl, p.el) + ekin_l)
    return c


# =============================================================================
# arrays (the indices depend on the dimension)
# =============================================================================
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


# =============================================================================
# time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """inverse of the stable time step of the hyperbolic fluxes: max over the phases of
    sum_d (c_k + |v_k,d|) / h"""
    eg: Eos = p.eg
    el: Eos = p.el
    cg: float = eos_soundspeed(q.mg / q.ag, q.Pg, eg)
    cl: float = eos_soundspeed(q.ml / (1.0 - q.ag), q.Pl, el)
    Vg: float = 0.0
    Vl: float = 0.0
    for d in range(dim):
        Vg += cg + pk.fabs(vel(q, 0, d))
        Vl += cl + pk.fabs(vel(q, 1, d))
    return pk.fmax(Vg / h, Vl / h)


# =============================================================================
# states of the problems: rhog, rhol, ag, Pg, Pl, Vx, Vy, Vz (the two phases at the same
# velocity); mixture of mass m at pressure P; geometry
# =============================================================================
@pk.function
def two_phase_state(rhog: float, rhol: float, ag: float, Pg: float, Pl: float, vx: float, vy: float, vz: float,
                    dim: int) -> Prim:
    """state of densities rhog, rhol, gas volume fraction ag, pressures Pg, Pl, the two phases at
    the velocity vx, vy, vz"""
    q: Prim = zero_prim()
    q.ag = ag
    q.mg = rhog * q.ag
    q.ml = rhol * (1.0 - q.ag)
    q.Pg = Pg
    q.Pl = Pl
    set_vel(q, 0, 0, vx)
    set_vel(q, 1, 0, vx)
    set_vel(q, 0, 1, vy)
    set_vel(q, 1, 1, vy)
    if dim == 3:
        set_vel(q, 0, 2, vz)
        set_vel(q, 1, 2, vz)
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
def dist2(x: float, y: float, z: float, xc: float, yc: float, zc: float, dim: int) -> float:
    """squared distance to the point xc, yc, zc"""
    d2: float = 0.0
    d2 += (x - xc) * (x - xc)
    d2 += (y - yc) * (y - yc)
    if dim == 3:
        d2 += (z - zc) * (z - zc)
    return d2


# =============================================================================
# interface terms of the Baer-Nunziato model (closures: interface_mode)
# =============================================================================
@pk.function
def interface_pressure(u: Cons, p: Params, dim: int) -> float:
    eken1: float = 0.0
    eken2: float = 0.0
    for d in range(dim):
        eken1 += mom(u, 0, d) * mom(u, 0, d) / (u.mg * u.mg)
        eken2 += mom(u, 1, d) * mom(u, 1, d) / (u.ml * u.ml)
    p1: float = eos_pressure(u.mg / u.ag, u.Eg / u.mg - 0.5 * eken1, p.eg)
    p2: float = eos_pressure(u.ml / (1.0 - u.ag), u.El / u.ml - 0.5 * eken2, p.el)
    if p.mode == 1:
        return p2
    if p.mode == 2:
        return p1
    if p.mode == 3 or p.mode == 4:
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


@pk.function
def add_interface_terms(F: Cons, u: Cons, alpha: float, p: Params, dim: int) -> None:
    """non-conservative interface terms of the Baer-Nunziato model seen by a cell of state u
    (rotated), alpha the volume fraction at the face"""
    Ui: float = interface_velocity(u, p.mode)
    Pi: float = interface_pressure(u, p, dim)
    F.ag += alpha * Ui
    F.mgx -= alpha * Pi
    F.mlx += alpha * Pi
    F.Eg -= alpha * Pi * Ui
    F.El += alpha * Pi * Ui


# =============================================================================
# reconstruction of the face states (MUSCL), rotations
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
def divide_prim(g: Prim, h: float, dim: int) -> None:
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
    """reverse the normal momenta (d), or all of them (d < 0), of the two phases"""
    for k in range(2):
        for i in range(dim):
            if d < 0 or i == d:
                set_mom(u, k, i, -mom(u, k, i))


@pk.function
def negate_prim(g: Prim) -> None:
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
def reverse_velocities(q: Prim, d: int, noslip: int, dim: int) -> None:
    """reverse the normal velocities (d), or all of them (noslip), of the two phases"""
    for k in range(2):
        for i in range(dim):
            if noslip == 1 or i == d:
                set_vel(q, k, i, -vel(q, k, i))


@pk.function
def noslip_gradient(g: Prim, qc: Prim, d: int, upper: int, h: float, dim: int) -> None:
    """gradient of the tangential velocities of the two phases at a no-slip wall"""
    for k in range(2):
        for i in range(dim):
            if i != d:
                if upper == 1:
                    set_vel(g, k, i, 2 * (-vel(qc, k, i)) / h)
                else:
                    set_vel(g, k, i, -2 * (-vel(qc, k, i)) / h)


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


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    A[iOct][0][f] = F.mg * dtdx
    A[iOct][1 + dim][f] = F.Eg * dtdx
    A[iOct][2 + dim][f] = F.ml * dtdx
    A[iOct][3 + 2 * dim][f] = F.El * dtdx
    A[iOct][4 + 2 * dim][f] = F.ag * dtdx
    for d in range(dim):
        A[iOct][1 + d][f] = mom(F, 0, d) * dtdx
        A[iOct][3 + dim + d][f] = mom(F, 1, d) * dtdx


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
