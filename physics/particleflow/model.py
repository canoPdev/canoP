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
                 cfl_velocity: float, thresh_rho: float, thresh_var: float):
        self.tau: float = tau
        self.tau_BGK: float = tau_BGK
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.cfl_velocity: float = cfl_velocity
        self.thresh_rho: float = thresh_rho
        self.thresh_var: float = thresh_var


@pk.function
def make_params(m: ModelParameters) -> Params:
    """Return the parameters of the model from the named parameters (params of __init__.py)."""
    return Params(m.tau, m.tau_BGK, m.gravity_x, m.gravity_y, m.gravity_z, m.cfl_velocity, m.thresh_rho,
                  m.thresh_var)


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
