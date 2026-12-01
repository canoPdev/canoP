# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernel functions of the particleflow model: states, inversion of the moments, face states, walls.

This file is compiled into every kernel of the model (``loops.py``), with the option files of the
categories the kernel uses; the option files import it and call its functions.

States (classes ``Prim`` and ``Cons``, with the components of 3D, those of z unused in 2D) and their
arrays ``[octant][variable][cell]``, d being the dimension::

    conservative  M0, M1 (d), M2 (lower triangle: xx, xy, yy[, xz, yz, zz]), M3 (d), Uf (d)
    primitive     n1, n2, V1 (d), V2 (d), Uf (d)

``M3_i`` is the diagonal third-order moment ``int v_i^3 f``. The two nodes ``(n1, V1)`` and
``(n2, V2)`` are labelled so that ``n1 >= n2``; an empty node has a zero density and velocity.

``Params`` (built by ``make_params``) holds the parameters of the model, from the named parameters
``ModelParameters`` (``params`` of ``__init__.py``).
"""
import pykokkos as pk


# =============================================================================
# States and parameters
# =============================================================================
# Primitive state: densities and velocities of the two nodes, velocity of the carrier fluid
@pk.classtype
class Prim:
    def __init__(self, n1: float, n2: float, V1x: float, V1y: float, V1z: float, V2x: float, V2y: float,
                 V2z: float, Ufx: float, Ufy: float, Ufz: float):
        self.n1: float = n1
        self.n2: float = n2
        self.V1x: float = V1x
        self.V1y: float = V1y
        self.V1z: float = V1z
        self.V2x: float = V2x
        self.V2y: float = V2y
        self.V2z: float = V2z
        self.Ufx: float = Ufx
        self.Ufy: float = Ufy
        self.Ufz: float = Ufz


# Conservative state: moments of order 0 to 3 of the velocity distribution, velocity of the carrier
@pk.classtype
class Cons:
    def __init__(self, M0: float, M1x: float, M1y: float, M1z: float, M2xx: float, M2xy: float, M2yy: float,
                 M2xz: float, M2yz: float, M2zz: float, M3x: float, M3y: float, M3z: float, Ufx: float, Ufy: float,
                 Ufz: float):
        self.M0: float = M0
        self.M1x: float = M1x
        self.M1y: float = M1y
        self.M1z: float = M1z
        self.M2xx: float = M2xx
        self.M2xy: float = M2xy
        self.M2yy: float = M2yy
        self.M2xz: float = M2xz
        self.M2yz: float = M2yz
        self.M2zz: float = M2zz
        self.M3x: float = M3x
        self.M3y: float = M3y
        self.M3z: float = M3z
        self.Ufx: float = Ufx
        self.Ufy: float = Ufy
        self.Ufz: float = Ufz


# Parameters of the model, built by make_params
@pk.classtype
class Params:
    def __init__(self, tau: float, tau_BGK: float, gravity_x: float, gravity_y: float, gravity_z: float,
                 cfl_velocity: float, energy_preserving: int, thresh_rho: float, thresh_var: float):
        self.tau: float = tau
        self.tau_BGK: float = tau_BGK
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.cfl_velocity: float = cfl_velocity
        self.energy_preserving: int = energy_preserving
        self.thresh_rho: float = thresh_rho
        self.thresh_var: float = thresh_var


@pk.function
def make_params(m: ModelParameters) -> Params:
    """Return the parameters of the model from the named parameters (params of __init__.py)."""
    return Params(m.tau, m.tau_BGK, m.gravity_x, m.gravity_y, m.gravity_z, m.cfl_velocity, m.energy_preserving,
                  m.thresh_rho, m.thresh_var)


@pk.function
def gravity(p: Params, d: int) -> float:
    """Return the component d of the gravity."""
    if d == 0:
        return p.gravity_x
    if d == 1:
        return p.gravity_y
    return p.gravity_z


@pk.function
def zero_prim() -> Prim:
    """Return a primitive state with every variable zero."""
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    """Return a conservative state with every variable zero."""
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


# =============================================================================
# Components
# =============================================================================
@pk.function
def vel(q: Prim, k: int, d: int) -> float:
    """Return the component d of the velocity of the node k (1 or 2)."""
    if k == 1:
        if d == 0:
            return q.V1x
        if d == 1:
            return q.V1y
        return q.V1z
    if d == 0:
        return q.V2x
    if d == 1:
        return q.V2y
    return q.V2z


@pk.function
def set_vel(q: Prim, k: int, d: int, v: float) -> None:
    """Set the component d of the velocity of the node k (1 or 2)."""
    if k == 1:
        if d == 0:
            q.V1x = v
        elif d == 1:
            q.V1y = v
        else:
            q.V1z = v
    else:
        if d == 0:
            q.V2x = v
        elif d == 1:
            q.V2y = v
        else:
            q.V2z = v


@pk.function
def uf_prim(q: Prim, d: int) -> float:
    """Return the component d of the velocity of the carrier fluid of a primitive state."""
    if d == 0:
        return q.Ufx
    if d == 1:
        return q.Ufy
    return q.Ufz


@pk.function
def set_uf_prim(q: Prim, d: int, v: float) -> None:
    """Set the component d of the velocity of the carrier fluid of a primitive state."""
    if d == 0:
        q.Ufx = v
    elif d == 1:
        q.Ufy = v
    else:
        q.Ufz = v


@pk.function
def uf_cons(u: Cons, d: int) -> float:
    """Return the component d of the velocity of the carrier fluid of a conservative state."""
    if d == 0:
        return u.Ufx
    if d == 1:
        return u.Ufy
    return u.Ufz


@pk.function
def set_uf_cons(u: Cons, d: int, v: float) -> None:
    """Set the component d of the velocity of the carrier fluid of a conservative state."""
    if d == 0:
        u.Ufx = v
    elif d == 1:
        u.Ufy = v
    else:
        u.Ufz = v


@pk.function
def m1(u: Cons, d: int) -> float:
    """Return the component d of the first-order moment."""
    if d == 0:
        return u.M1x
    if d == 1:
        return u.M1y
    return u.M1z


@pk.function
def set_m1(u: Cons, d: int, v: float) -> None:
    """Set the component d of the first-order moment."""
    if d == 0:
        u.M1x = v
    elif d == 1:
        u.M1y = v
    else:
        u.M1z = v


@pk.function
def sym(i: int, j: int) -> int:
    """Return the index of the component (i, j) of a symmetric tensor in its lower triangle.

    xx 0, xy 1, yy 2, xz 3, yz 4, zz 5.
    """
    if i < j:
        return j * (j + 1) // 2 + i
    return i * (i + 1) // 2 + j


@pk.function
def sym_row(k: int) -> int:
    """Return the row i of the component k of the lower triangle of a symmetric tensor (i >= j)."""
    if k == 0:
        return 0
    if k <= 2:
        return 1
    return 2


@pk.function
def sym_col(k: int) -> int:
    """Return the column j of the component k of the lower triangle of a symmetric tensor (i >= j)."""
    if k == 0 or k == 1 or k == 3:
        return 0
    if k == 2 or k == 4:
        return 1
    return 2


@pk.function
def m2(u: Cons, i: int, j: int) -> float:
    """Return the component (i, j) of the second-order moment."""
    k: int = sym(i, j)
    if k == 0:
        return u.M2xx
    if k == 1:
        return u.M2xy
    if k == 2:
        return u.M2yy
    if k == 3:
        return u.M2xz
    if k == 4:
        return u.M2yz
    return u.M2zz


@pk.function
def set_m2(u: Cons, i: int, j: int, v: float) -> None:
    """Set the component (i, j) of the second-order moment."""
    k: int = sym(i, j)
    if k == 0:
        u.M2xx = v
    elif k == 1:
        u.M2xy = v
    elif k == 2:
        u.M2yy = v
    elif k == 3:
        u.M2xz = v
    elif k == 4:
        u.M2yz = v
    else:
        u.M2zz = v


@pk.function
def m3(u: Cons, d: int) -> float:
    """Return the component d of the diagonal third-order moment."""
    if d == 0:
        return u.M3x
    if d == 1:
        return u.M3y
    return u.M3z


@pk.function
def set_m3(u: Cons, d: int, v: float) -> None:
    """Set the component d of the diagonal third-order moment."""
    if d == 0:
        u.M3x = v
    elif d == 1:
        u.M3y = v
    else:
        u.M3z = v


# =============================================================================
# Arrays
# =============================================================================
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    """Return the conservative state of the cell ic of the octant iOct of the array A."""
    u: Cons = zero_cons()
    u.M0 = A[iOct][0][ic]
    if dim == 3:
        u.M1x = A[iOct][1][ic]
        u.M1y = A[iOct][2][ic]
        u.M1z = A[iOct][3][ic]
        u.M2xx = A[iOct][4][ic]
        u.M2xy = A[iOct][5][ic]
        u.M2yy = A[iOct][6][ic]
        u.M2xz = A[iOct][7][ic]
        u.M2yz = A[iOct][8][ic]
        u.M2zz = A[iOct][9][ic]
        u.M3x = A[iOct][10][ic]
        u.M3y = A[iOct][11][ic]
        u.M3z = A[iOct][12][ic]
        u.Ufx = A[iOct][13][ic]
        u.Ufy = A[iOct][14][ic]
        u.Ufz = A[iOct][15][ic]
    else:
        u.M1x = A[iOct][1][ic]
        u.M1y = A[iOct][2][ic]
        u.M2xx = A[iOct][3][ic]
        u.M2xy = A[iOct][4][ic]
        u.M2yy = A[iOct][5][ic]
        u.M3x = A[iOct][6][ic]
        u.M3y = A[iOct][7][ic]
        u.Ufx = A[iOct][8][ic]
        u.Ufy = A[iOct][9][ic]
    return u


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, u: Cons) -> None:
    """Store the conservative state u in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = u.M0
    if dim == 3:
        A[iOct][1][ic] = u.M1x
        A[iOct][2][ic] = u.M1y
        A[iOct][3][ic] = u.M1z
        A[iOct][4][ic] = u.M2xx
        A[iOct][5][ic] = u.M2xy
        A[iOct][6][ic] = u.M2yy
        A[iOct][7][ic] = u.M2xz
        A[iOct][8][ic] = u.M2yz
        A[iOct][9][ic] = u.M2zz
        A[iOct][10][ic] = u.M3x
        A[iOct][11][ic] = u.M3y
        A[iOct][12][ic] = u.M3z
        A[iOct][13][ic] = u.Ufx
        A[iOct][14][ic] = u.Ufy
        A[iOct][15][ic] = u.Ufz
    else:
        A[iOct][1][ic] = u.M1x
        A[iOct][2][ic] = u.M1y
        A[iOct][3][ic] = u.M2xx
        A[iOct][4][ic] = u.M2xy
        A[iOct][5][ic] = u.M2yy
        A[iOct][6][ic] = u.M3x
        A[iOct][7][ic] = u.M3y
        A[iOct][8][ic] = u.Ufx
        A[iOct][9][ic] = u.Ufy


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    """Return the primitive state of the cell ic of the octant iOct of the array A."""
    q: Prim = zero_prim()
    q.n1 = A[iOct][0][ic]
    q.n2 = A[iOct][1][ic]
    if dim == 3:
        q.V1x = A[iOct][2][ic]
        q.V1y = A[iOct][3][ic]
        q.V1z = A[iOct][4][ic]
        q.V2x = A[iOct][5][ic]
        q.V2y = A[iOct][6][ic]
        q.V2z = A[iOct][7][ic]
        q.Ufx = A[iOct][8][ic]
        q.Ufy = A[iOct][9][ic]
        q.Ufz = A[iOct][10][ic]
    else:
        q.V1x = A[iOct][2][ic]
        q.V1y = A[iOct][3][ic]
        q.V2x = A[iOct][4][ic]
        q.V2y = A[iOct][5][ic]
        q.Ufx = A[iOct][6][ic]
        q.Ufy = A[iOct][7][ic]
    return q


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    """Store the primitive state q in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = q.n1
    A[iOct][1][ic] = q.n2
    if dim == 3:
        A[iOct][2][ic] = q.V1x
        A[iOct][3][ic] = q.V1y
        A[iOct][4][ic] = q.V1z
        A[iOct][5][ic] = q.V2x
        A[iOct][6][ic] = q.V2y
        A[iOct][7][ic] = q.V2z
        A[iOct][8][ic] = q.Ufx
        A[iOct][9][ic] = q.Ufy
        A[iOct][10][ic] = q.Ufz
    else:
        A[iOct][2][ic] = q.V1x
        A[iOct][3][ic] = q.V1y
        A[iOct][4][ic] = q.V2x
        A[iOct][5][ic] = q.V2y
        A[iOct][6][ic] = q.Ufx
        A[iOct][7][ic] = q.Ufy


# =============================================================================
# Derived output fields
# =============================================================================
@pk.function
def derived_field(k: int, u: Cons, q: Prim, p: Params, dim: int) -> float:
    """Return the derived output field k (``derived`` of ``variables`` of __init__.py).

    The mean velocity ``Up_i = M1_i / M0`` (k < d), the covariance
    ``a_ij = M2_ij / M0 - Up_i Up_j``, then the central third-order moments
    ``a_iii = M3_i / M0 - Up_i^3 - 3 a_ii Up_i`` (zero when a_ii <= thresh_var); all zero in vacuum.
    """
    rho: float = u.M0
    if rho <= p.thresh_rho:
        return 0.0
    ns: int = dim * (dim + 1) // 2
    if k < dim:
        return m1(u, k) / rho
    if k < dim + ns:
        ia: int = sym_row(k - dim)
        ja: int = sym_col(k - dim)
        return m2(u, ia, ja) / rho - m1(u, ia) * m1(u, ja) / (rho * rho)
    ib: int = k - dim - ns
    vi: float = m1(u, ib) / rho
    aii: float = m2(u, ib, ib) / rho - vi * vi
    if aii <= p.thresh_var:
        return 0.0
    return m3(u, ib) / rho - vi * vi * vi - 3.0 * aii * vi


# =============================================================================
# Moments of the nodes and inversion
# =============================================================================
@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
    """Return the moments of the two nodes of q, and its carrier velocity."""
    w: Cons = zero_cons()
    w.M0 = q.n1 + q.n2
    for i in range(dim):
        set_uf_cons(w, i, uf_prim(q, i))
        v1: float = vel(q, 1, i)
        v2: float = vel(q, 2, i)
        set_m1(w, i, q.n1 * v1 + q.n2 * v2)
        set_m3(w, i, q.n1 * v1 * v1 * v1 + q.n2 * v2 * v2 * v2)
        for j in range(i + 1):
            set_m2(w, i, j, q.n1 * v1 * vel(q, 1, j) + q.n2 * v2 * vel(q, 2, j))
    return w


@pk.function
def swap_nodes(r: Prim) -> None:
    """Exchange the two nodes of r."""
    n: float = r.n1
    r.n1 = r.n2
    r.n2 = n
    t: float = r.V1x
    r.V1x = r.V2x
    r.V2x = t
    t = r.V1y
    r.V1y = r.V2y
    r.V2y = t
    t = r.V1z
    r.V1z = r.V2z
    r.V2z = t


@pk.function
def cons_to_prim(w: Cons, p: Params, dim: int) -> Prim:
    """Return the two nodes of the moments w (inversion of the moments), with its carrier velocity.

    With the mean velocity v, the covariance a_ij and the central third-order moments b_i, the
    nodes lie on the line through v along the main axis m (largest variance): their weights give the
    skewness b_m of that axis, ``n1,2 = rho (1 +- beta) / 2`` with
    ``beta = b_m / sqrt(b_m^2 + 4 a_mm^3)``, and the deviations along the axis i are proportional to
    the cross correlation a_im. A cell whose variances sum below thresh_var has one node, at v; a
    density below thresh_rho is vacuum.
    """
    r: Prim = zero_prim()
    for d in range(dim):
        set_uf_prim(r, d, uf_cons(w, d))
    rho: float = w.M0
    if rho <= p.thresh_rho:
        return r

    # Mean velocity v, covariance a (lower triangle) and central third-order moments b
    v: List[float] = [0.0, 0.0, 0.0]
    for d in range(dim):
        v[d] = m1(w, d) / rho
    a: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for i in range(dim):
        for j in range(i + 1):
            a[sym(i, j)] = m2(w, i, j) / rho - v[i] * v[j]
    b: List[float] = [0.0, 0.0, 0.0]
    for i in range(dim):
        b[i] = m3(w, i) / rho - 3.0 * m2(w, i, i) / rho * v[i] + 2.0 * v[i] * v[i] * v[i]

    # Negative variances come from rounding errors on realizable moments: zero
    var: float = 0.0
    for i in range(dim):
        if a[sym(i, i)] < 0.0:
            a[sym(i, i)] = 0.0
        var += a[sym(i, i)]

    # Main axis: the largest variance; none when the variances vanish
    im: int = -1
    if var > p.thresh_var:
        amax: float = 0.0
        for i in range(dim):
            if a[sym(i, i)] > amax:
                im = i
                amax = a[sym(i, i)]
    if im == -1:
        r.n1 = rho
        for d in range(dim):
            set_vel(r, 1, d, v[d])
        return r

    if p.energy_preserving == 1:
        for i in range(dim):
            for j in range(i):
                aij: float = a[sym(i, j)]
                sq: float = pk.sqrt(a[sym(i, i)] * a[sym(j, j)])
                if aij > 0.0:
                    a[sym(i, j)] = sq
                elif aij < 0.0:
                    a[sym(i, j)] = -sq

    amm: float = a[sym(im, im)]
    beta: float = b[im] / pk.sqrt(b[im] * b[im] + 4.0 * amm * amm * amm)

    n1: float = rho * (1.0 + beta) / 2.0
    n2: float = rho * (1.0 - beta) / 2.0
    if n1 <= p.thresh_rho and n2 <= p.thresh_rho:
        return r
    if n1 <= p.thresh_rho or n2 <= p.thresh_rho:
        # One node left: the mean velocity
        r.n1 = rho
        for d in range(dim):
            set_vel(r, 1, d, v[d])
        return r
    r.n1 = n1
    r.n2 = n2
    sm: float = pk.sqrt(amm)
    s12: float = pk.sqrt(n2 / n1)
    s21: float = pk.sqrt(n1 / n2)
    for i in range(dim):
        dev: float = a[sym(i, im)] / sm
        if i == im:
            dev = sm
        set_vel(r, 1, i, v[i] - dev * s12)
        set_vel(r, 2, i, v[i] + dev * s21)
    if r.n2 > r.n1:
        swap_nodes(r)
    return r


# =============================================================================
# Time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """Return the inverse stable time step, ``max(sum_d |V1_d|, sum_d |V2_d|, cfl_velocity) / h``."""
    s1: float = 0.0
    s2: float = 0.0
    for d in range(dim):
        s1 += pk.fabs(vel(q, 1, d))
        s2 += pk.fabs(vel(q, 2, d))
    return pk.fmax(p.cfl_velocity, pk.fmax(s1, s2)) / h


# =============================================================================
# Face states, rotations
# =============================================================================
@pk.function
def rotate_prim(q: Prim, d: int) -> None:
    """Swap the components x and d of the velocities: the direction d becomes x, and back."""
    t: float = 0.0
    if d == 1:
        t = q.V1x
        q.V1x = q.V1y
        q.V1y = t
        t = q.V2x
        q.V2x = q.V2y
        q.V2y = t
        t = q.Ufx
        q.Ufx = q.Ufy
        q.Ufy = t
    elif d == 2:
        t = q.V1x
        q.V1x = q.V1z
        q.V1z = t
        t = q.V2x
        q.V2x = q.V2z
        q.V2z = t
        t = q.Ufx
        q.Ufx = q.Ufz
        q.Ufz = t


@pk.function
def rotate_cons(u: Cons, d: int) -> None:
    """Swap the axes x and d of the moments: the direction d becomes x, and back."""
    t: float = 0.0
    if d == 1:
        t = u.M1x
        u.M1x = u.M1y
        u.M1y = t
        t = u.M2xx
        u.M2xx = u.M2yy
        u.M2yy = t
        t = u.M2xz
        u.M2xz = u.M2yz
        u.M2yz = t
        t = u.M3x
        u.M3x = u.M3y
        u.M3y = t
        t = u.Ufx
        u.Ufx = u.Ufy
        u.Ufy = t
    elif d == 2:
        t = u.M1x
        u.M1x = u.M1z
        u.M1z = t
        t = u.M2xx
        u.M2xx = u.M2zz
        u.M2zz = t
        t = u.M2xy
        u.M2xy = u.M2yz
        u.M2yz = t
        t = u.M3x
        u.M3x = u.M3z
        u.M3z = t
        t = u.Ufx
        u.Ufx = u.Ufz
        u.Ufz = t


@pk.function
def combine_prim(a: Prim, wa: float, b: Prim, wb: float, dim: int) -> Prim:
    """Return wa a + wb b, variable by variable (state and gradients at a face for the diffusion)."""
    q: Prim = zero_prim()
    q.n1 = wa * a.n1 + wb * b.n1
    q.n2 = wa * a.n2 + wb * b.n2
    for d in range(dim):
        set_vel(q, 1, d, wa * vel(a, 1, d) + wb * vel(b, 1, d))
        set_vel(q, 2, d, wa * vel(a, 2, d) + wb * vel(b, 2, d))
        set_uf_prim(q, d, wa * uf_prim(a, d) + wb * uf_prim(b, d))
    return q


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    """Return the state of the cell (c0, c1, c2) at its face of side s (+1 upper, -1 lower).

    Quasi-second order (Vikas et al. 2011): at second order (so2 == 2), the densities of the nodes
    get half their limited slope, their velocities stay those of the cell. The face densities lie
    between those of the neighbour cells, so they are not negative.
    """
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        ics: int = cell_index(c0, c1, c2, bx + 2, 1, dim)
        q.n1 += 0.5 * s * S[iOct][0][ics]
        q.n2 += 0.5 * s * S[iOct][1][ics]
    return q


# =============================================================================
# Walls: face states at the faces of the domain. Kinds of treatment (wall_kind of the boundary
# condition): 1 reflective, 2 no-slip, 3 outflow, 4 imposed state (the state of the ghost cell),
# 5 the reconstructed face state of the ghost cell
# =============================================================================
@pk.function
def reverse_velocities(q: Prim, d: int, noslip: int, dim: int) -> None:
    """Reverse the component d of the velocities of the nodes, or every component when noslip == 1."""
    for k in range(dim):
        if noslip == 1 or k == d:
            set_vel(q, 1, k, -vel(q, 1, k))
            set_vel(q, 2, k, -vel(q, 2, k))


@pk.function
def reflect_moments(u: Cons, d: int, dim: int) -> None:
    """Mirror the moments through a plane of normal d: the moments odd in v_d change sign."""
    set_m1(u, d, -m1(u, d))
    set_m3(u, d, -m3(u, d))
    for j in range(dim):
        if j != d:
            set_m2(u, d, j, -m2(u, d, j))


@pk.function
def wall_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    """Return the ghost face state at a face of the domain of normal d, for the kind of wall.

    qin is the face state of the inside cell, qghost the state of the ghost cell and qface the
    reconstructed face state of the ghost cell. Kinds 1 to 3 take qin, with the normal velocity (1)
    or every velocity (2) of the nodes reversed, or unchanged (3); kind 4 takes qghost; the other
    kinds keep qface.
    """
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        q = qin
        if kind != 3:
            noslip: int = 0
            if kind == 2:
                noslip = 1
            reverse_velocities(q, d, noslip, dim)
    elif kind == 4:
        q = qghost
    return q


@pk.function
def wall_gradient(kind: int, d: int, gin: Prim, dim: int) -> Prim:
    """Return the difference of the ghost cell along a direction tangential to a face of normal d.

    Mirror image of that of the inside cell gin (diffusion fluxes; this model has none).
    """
    g: Prim = gin
    if kind == 4:
        g = zero_prim()
    elif kind == 1 or kind == 2:
        noslip: int = 0
        if kind == 2:
            noslip = 1
        reverse_velocities(g, d, noslip, dim)
    return g


# =============================================================================
# Fluxes of a face
# =============================================================================
@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    """Add the flux D to the flux F."""
    F.M0 += D.M0
    F.M1x += D.M1x
    F.M1y += D.M1y
    F.M1z += D.M1z
    F.M2xx += D.M2xx
    F.M2xy += D.M2xy
    F.M2yy += D.M2yy
    F.M2xz += D.M2xz
    F.M2yz += D.M2yz
    F.M2zz += D.M2zz
    F.M3x += D.M3x
    F.M3y += D.M3y
    F.M3z += D.M3z
    F.Ufx += D.Ufx
    F.Ufy += D.Ufy
    F.Ufz += D.Ufz


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    """Store the flux F times dtdx = dt / h in the face f of the octant iOct of the array A."""
    G: Cons = zero_cons()
    G.M0 = F.M0 * dtdx
    G.M1x = F.M1x * dtdx
    G.M1y = F.M1y * dtdx
    G.M1z = F.M1z * dtdx
    G.M2xx = F.M2xx * dtdx
    G.M2xy = F.M2xy * dtdx
    G.M2yy = F.M2yy * dtdx
    G.M2xz = F.M2xz * dtdx
    G.M2yz = F.M2yz * dtdx
    G.M2zz = F.M2zz * dtdx
    G.M3x = F.M3x * dtdx
    G.M3y = F.M3y * dtdx
    G.M3z = F.M3z * dtdx
    G.Ufx = F.Ufx * dtdx
    G.Ufy = F.Ufy * dtdx
    G.Ufz = F.Ufz * dtdx
    store_cons(A, iOct, f, dim, G)


# =============================================================================
# Relaxations: exact maps of the moments
# =============================================================================
@pk.function
def affine_velocity_map(w: Cons, alpha: float, bx: float, by: float, bz: float, dim: int) -> None:
    """Map every velocity v of the distribution of w to ``alpha v + beta``: exact on the moments.

    ``M1 -> alpha M1 + beta M0``, ``M2_ij -> alpha^2 M2_ij + alpha (beta_j M1_i + beta_i M1_j) +
    beta_i beta_j M0``, ``M3_i -> alpha^3 M3_i + 3 alpha^2 beta_i M2_ii + 3 alpha beta_i^2 M1_i +
    beta_i^3 M0``. The moments stay realizable.
    """
    o: Cons = w
    beta: List[float] = [0.0, 0.0, 0.0]
    beta[0] = bx
    beta[1] = by
    beta[2] = bz
    for i in range(dim):
        bi: float = beta[i]
        set_m1(w, i, alpha * m1(o, i) + bi * o.M0)
        set_m3(w, i, alpha * alpha * alpha * m3(o, i) + 3.0 * alpha * alpha * bi * m2(o, i, i)
               + 3.0 * alpha * bi * bi * m1(o, i) + bi * bi * bi * o.M0)
        for j in range(i + 1):
            set_m2(w, i, j, alpha * alpha * m2(o, i, j) + alpha * (beta[j] * m1(o, i) + bi * m1(o, j))
                   + bi * beta[j] * o.M0)


@pk.function
def copy_cons(w: Cons, u: Cons) -> None:
    """Copy the state u into w."""
    w.M0 = u.M0
    w.M1x = u.M1x
    w.M1y = u.M1y
    w.M1z = u.M1z
    w.M2xx = u.M2xx
    w.M2xy = u.M2xy
    w.M2yy = u.M2yy
    w.M2xz = u.M2xz
    w.M2yz = u.M2yz
    w.M2zz = u.M2zz
    w.M3x = u.M3x
    w.M3y = u.M3y
    w.M3z = u.M3z
    w.Ufx = u.Ufx
    w.Ufy = u.Ufy
    w.Ufz = u.Ufz


# =============================================================================
# Geometry of the problems
# =============================================================================
@pk.function
def dist2(x: float, y: float, z: float, xc: float, yc: float, zc: float, dim: int) -> float:
    """Return the squared distance from (x, y, z) to the point (xc, yc, zc), z ignored in 2D."""
    d2: float = 0.0
    d2 += (x - xc) * (x - xc)
    d2 += (y - yc) * (y - yc)
    if dim == 3:
        d2 += (z - zc) * (z - zc)
    return d2


# =============================================================================
# Refinement: relative jump of a scalar
# =============================================================================
@pk.function
def scalar_gradient(qi: float, qj: float) -> float:
    """Return the relative jump of a scalar between two neighbour cells, in [0, 1].

    The jump is 0 when both values are below 0.001 in absolute value.
    """
    mx: float = pk.fmax(pk.fabs(qi), pk.fabs(qj))
    if mx < 0.001:
        return 0.0
    mx = pk.fabs(qi - qj) / mx
    return pk.fmax(pk.fmin(mx, 1.0), 0.0)
