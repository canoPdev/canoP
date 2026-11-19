# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host side shared by the physics of the models: parameters of the run, names of the options
(those of src/models/common.h and src/init/ProblemsCommon.h), geometry of the mesh."""
import fcntl
import os

import numpy as np
import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

try:
    import canop_cpp as _settings  # embedded in canoP: the parameters are recorded by Settings
except ImportError:  # outside canoP (tests): defaults only
    _settings = None

# ---- options (callback.*), same names and values as the C++ enums
HYPERBOLIC_FLUXES = {"none": 0, "hll_enabled": 1, "hllc_enabled": 2, "allregime_enabled": 3}
DIFFUSION_FLUXES = {"none": 0, "viscosity_enabled": 1, "conductivity_enabled": 2}
SOURCE_TERMS = {"none": 0, "gravity_enabled": 1, "pressure_relaxation_enabled": 2, "velocity_relaxation_enabled": 3}
BOUNDARY_CONDITIONS = {"dirichlet": 0, "neuman": 1, "reflective": 2, "noslip": 3, "poiseuille": 4, "jet": 5}

# treatment of a face of the domain (init/BoundaryConditions.h WallKind)
WALL_NONE, WALL_REFLECT, WALL_NOSLIP, WALL_OUTFLOW, WALL_IMPOSED, WALL_IMPOSED_PRESSURE, WALL_JET = range(7)

# refinement flags of kalypsso (AMRContext.h)
DO_COARSEN, DO_NOTHING, DO_REFINE = -1, 0, 1


def get_real(section, key, default):
    return _settings.get_real(section, key, default) if _settings else default


def get_int(section, key, default):
    return _settings.get_int(section, key, default) if _settings else default


def get_string(section, key, default):
    return _settings.get_string(section, key, default) if _settings else default


def from_name(table, name, what):
    if name not in table:
        raise ValueError("%s = %s is unknown (valid values: %s)" % (what, name, ", ".join(table)))
    return table[name]


def wall_kind(bc, face, jet_face, periodic):
    """treatment of the face of the domain (init/BoundaryConditions.h wall_kind)"""
    if periodic[face // 2]:
        return WALL_NONE
    if bc == BOUNDARY_CONDITIONS["reflective"]:
        return WALL_REFLECT
    if bc == BOUNDARY_CONDITIONS["noslip"]:
        return WALL_NOSLIP
    if bc == BOUNDARY_CONDITIONS["dirichlet"]:
        return WALL_IMPOSED
    if bc == BOUNDARY_CONDITIONS["neuman"]:
        return WALL_OUTFLOW
    if bc == BOUNDARY_CONDITIONS["poiseuille"]:
        return WALL_NOSLIP if face >= 2 else WALL_IMPOSED_PRESSURE
    if bc == BOUNDARY_CONDITIONS["jet"]:
        return WALL_JET if face == jet_face else WALL_REFLECT
    return WALL_NONE


def view(a, dtype=np.float64):
    """pykokkos view on a numpy array given by canoP (no copy)"""
    assert a.dtype == dtype and a.flags["C_CONTIGUOUS"], (a.dtype, a.flags)
    return pk.array(a)


def params_view(values):
    """a small array of parameters (copied once, kept by the host object)"""
    return pk.array(np.ascontiguousarray(values, dtype=np.float64))


_launched = set()


def _first_launch(workunit, launch):
    """pykokkos compiles a kernel at its first launch, in the cache directory, and takes a kernel as
    compiled as soon as its directory exists: the first launch of each kernel in a process holds a
    lock on the cache, so that the processes of a run (MPI) or of the tests compile it once and
    never load a kernel being compiled. The next launches only use the kernel loaded in memory."""
    if workunit in _launched:
        return launch()
    os.makedirs(_module_setup.BASE_DIR, exist_ok=True)
    with open(os.path.join(_module_setup.BASE_DIR, ".lock"), "w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)  # POSIX lock: shared by the nodes on GPFS
        try:
            res = launch()
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)
    _launched.add(workunit)
    return res


def run(n, workunit, **kwargs):
    """pk.parallel_for over n work items"""
    return _first_launch(workunit, lambda: pk.parallel_for(n, workunit, **kwargs))


def reduce_max(n, workunit, **kwargs):
    """pk.parallel_reduce (max) over n work items"""
    return _first_launch(workunit, lambda: pk.parallel_reduce(n, workunit, reducer=pk.Max, **kwargs))


class PhysicsBase:
    """geometry of the domain and of the mesh, given by canoP"""

    def __init__(self, dim, bx, xmin, length, periodic, scaling):
        self.dim = dim
        self.bx = bx
        self.xmin = xmin
        self.length = length
        self.periodic = periodic
        self.scaling = scaling
        self.ncells = bx**dim
        self.domain = params_view(list(xmin) + list(length))

    def update_mesh(self, num_owned, num_all, first_outside, num_outside, centers, dx, level, border, bc_in, bc_faces):
        """after each change of the mesh: centers [octant][d][cell] (owned and MPI ghost octants),
        dx (every octant), level and faces at the border of the domain (bit f), the inside
        octant mirrored by each outside octant and the faces it borders"""
        self.num_owned = num_owned
        self.num_all = num_all
        self.first_outside = first_outside
        self.num_outside = num_outside
        self.centers = view(centers)
        self.dx = view(dx)
        self.level = view(level, np.int32)
        self.border = view(border, np.int32)
        self.bc_in = view(bc_in, np.int32)
        self.bc_faces = view(bc_faces, np.int32)
