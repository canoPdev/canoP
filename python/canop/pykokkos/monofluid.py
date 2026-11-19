# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physics of the monofluid model with pykokkos (host side): parameters of the run, with the names
and default values of the C++ code (src/models/Monofluid.h, src/init/MonofluidProblems.h,
src/init/BoundaryConditions.h), and launch of the kernels of monofluid_kernels.py."""
import numpy as np
import pykokkos as pk

from canop.pykokkos import monofluid_kernels as K
from canop.pykokkos.common import (BOUNDARY_CONDITIONS, DIFFUSION_FLUXES, HYPERBOLIC_FLUXES, SOURCE_TERMS,
                                   PhysicsBase, from_name, get_int, get_real, get_string, params_view, reduce_max,
                                   run, view,
                                   wall_kind)

AXES = "xyz"
PROBLEMS = ["riemann_problem", "blast", "gresho", "rayleigh_taylor", "poiseuille", "conduction"]


def _point(section, default):
    return [get_real(section, a + "_c", default) for a in AXES]


class Physics(PhysicsBase):
    NCONS_2D = 4
    NPRIM_2D = 5

    def __init__(self, dim, bx, xmin, length, periodic, scaling):
        super().__init__(dim, bx, xmin, length, periodic, scaling)
        # model (Monofluid::Params): equation of state, gravity, all-regime flux
        eos = [get_real("param", "eosFluid." + k, d) for k, d in
               (("gamma", 1.666), ("q", 0.0), ("b", 0.0), ("pinf", 0.0), ("Cv", 1.0), ("mu", 0.0), ("eta", 0.0),
                ("kappa", 0.0))]
        get_real("param", "eosFluid.qp", 0.0)
        self.gravity = [get_real("param", "gravity_" + a, 0.0) for a in AXES]
        self.lowmach = get_int("param", "lowmach_correction_enabled", 0)
        self.K = get_real("param", "K", 1.1)
        self.par = params_view(eos + self.gravity)

        # numerical options (SchemeOptions)
        self.space_order = get_int("simulation", "space_order", 1)
        self.hyperbolic = from_name(HYPERBOLIC_FLUXES, get_string("callback", "hydrodynamics_flux", "none"),
                                    "callback.hydrodynamics_flux")
        self.viscosity = from_name(DIFFUSION_FLUXES, get_string("callback", "viscosity_flux", "none"),
                                   "callback.viscosity_flux")
        self.conductivity = from_name(DIFFUSION_FLUXES, get_string("callback", "conductivity_flux", "none"),
                                      "callback.conductivity_flux")
        slots = [from_name(SOURCE_TERMS, get_string("callback", key, "none"), "callback." + key)
                 for key in ("gravity_term", "pressure_relaxation_term", "velocity_relaxation_term")]
        if any(s in (SOURCE_TERMS["pressure_relaxation_enabled"], SOURCE_TERMS["velocity_relaxation_enabled"])
               for s in slots):
            raise ValueError("the relaxations are not available for the model monofluid")
        self.gravity_slots = sum(1 for s in slots if s == SOURCE_TERMS["gravity_enabled"])

        # initial condition
        name = get_string("callback", "initial_condition", "none")
        if name not in PROBLEMS:
            raise ValueError("callback.initial_condition = %s is not available for the model monofluid with pykokkos "
                             "(valid values: %s)" % (name, ", ".join(PROBLEMS)))
        self.problem = PROBLEMS.index(name)
        self.ppar = params_view(self._problem_params(name))

        # boundary conditions
        bc_name = get_string("callback", "boundary_condition", "neuman")
        self.bc = from_name(BOUNDARY_CONDITIONS, bc_name, "callback.boundary_condition")
        if bc_name == "jet":
            raise ValueError("callback.boundary_condition = jet is not available for the model monofluid")
        bpar = [0.0] * 32
        if bc_name == "dirichlet":
            for f in range(6):
                fs = "face%d." % f
                bpar[5 * f: 5 * f + 5] = [get_real("dirichlet", fs + "m", 1.0), get_real("dirichlet", fs + "P", 1.0)] + \
                    [get_real("dirichlet", fs + "V" + AXES[d], 0.0) if d < dim else 0.0 for d in range(3)]
        if bc_name == "poiseuille":
            bpar[30] = get_real("poiseuille", "P0", 0.0240096)
            bpar[31] = get_real("poiseuille", "gradP", -8E-6)
        self.bpar = params_view(bpar)
        self.walls = pk.array(np.array([wall_kind(self.bc, f, -1, periodic) for f in range(6)], dtype=np.int32))

        # refinement criterion: those of canoP-legacy, or <variable>_gradient
        self.criterion = self._criterion(get_string("callback", "refine_condition", "any_gradient"))
        self.eps_refine = get_real("amr", "epsilon_refine", 0.01)
        self.eps_coarsen = get_real("amr", "epsilon_coarsen", 0.001)

    # ---- parameters
    def _problem_params(self, name):
        dim = self.dim
        if name == "riemann_problem":
            p = [get_real(name, "x0", 0.5)]
            for side, sign in (("left", -1.0), ("right", 1.0)):
                v = [get_real(name, "V%s_%s" % (AXES[d], side), sign * 2.0 if d == 0 else 0.0) if d < dim else 0.0
                     for d in range(3)]
                p += [get_real(name, "m_" + side, 1.0), get_real(name, "P_" + side, 0.4)] + v
            return p
        if name == "blast":
            return _point(name, 0.5) + [get_real(name, "radius", 0.25), get_real(name, "m_in", 1.0),
                                        get_real(name, "P_in", 10.0), get_real(name, "m_out", 1.2),
                                        get_real(name, "P_out", 1.0)]
        if name == "gresho":
            return [get_real(name, "x_c", 0.5), get_real(name, "y_c", 0.5), get_real(name, "m", 1.0),
                    get_real(name, "mach", 0.01)]
        if name == "rayleigh_taylor":
            if get_int(name, "randomEnabled", 0):
                raise ValueError("rayleigh_taylor.randomEnabled = 1 is not available with pykokkos")
            get_int(name, "rand_seed", 12)
            return [get_real(name, "m_down", 1.0), get_real(name, "m_up", 2.0), get_real("param", "gravity_x", -0.1),
                    get_real(name, "x0", 1.5), get_real(name, "P0", 1.0), get_real(name, "amplitude", 0.01),
                    float(get_int(name, "perturb_mode", 1)), get_real(name, "perturb_width", 0.05)]
        if name == "poiseuille":
            return [get_real(name, "m0", 1.0), get_real(name, "P0", 0.0240096), get_real(name, "gradP", -8E-6)]
        # conduction
        return _point(name, 0.5) + [get_real(name, "radius", 0.1), get_real(name, "m_c", 1.0),
                                    get_real(name, "P_c", 100.0), get_real(name, "m_out", 1.0),
                                    get_real(name, "P_out", 1.0)]

    def _criterion(self, name):
        """(legacy id, kind 0 cons / 1 prim, index, number of components)"""
        legacy = ["m_gradient", "mV_gradient", "mE_gradient", "any_gradient"]
        if name in legacy:
            return (legacy.index(name), 0, 0, 1)
        variables = {"mE_gradient": (0, 1, 1), "mV_gradient": (0, 2, self.dim), "P_gradient": (1, 1, 1),
                     "T_gradient": (1, 2, 1), "V_gradient": (1, 3, self.dim)}
        if name not in variables:
            raise ValueError("callback.refine_condition = %s is not available for the model monofluid (valid values: "
                             "%s)" % (name, ", ".join(legacy + [v for v in variables if v not in legacy])))
        kind, index, ncomp = variables[name]
        return (-1, kind, index, ncomp)

    # ---- kernels
    def refine_needs_primitive(self):
        return self.criterion[0] < 0 and self.criterion[1] == 1

    def initial_condition(self, U, num_owned):
        run(num_owned * self.ncells, K.initial_condition_kernel, U=view(U), centers=self.centers,
                        par=self.par, ppar=self.ppar, domain=self.domain, problem=self.problem, ncells=self.ncells,
                        dim=self.dim)

    def fill_boundaries(self, U):
        if self.num_outside > 0:
            run(self.num_outside * self.ncells, K.boundary_kernel, U=view(U), centers=self.centers,
                            bc_in=self.bc_in, bc_faces=self.bc_faces, par=self.par, bpar=self.bpar,
                            domain=self.domain, bc=self.bc, first_out=self.first_outside, bx=self.bx, dim=self.dim)

    def cons_to_prim(self, U, Q, num):
        ncells = U.shape[2]
        if num > 0:
            run(num * ncells, K.cons_to_prim_kernel, U=view(U), Q=view(Q), par=self.par, ncells=ncells,
                            dim=self.dim)

    def max_inv_dt(self, U):
        args = dict(U=view(U), dx=self.dx, par=self.par, ncells=self.ncells, dim=self.dim,
                    hyperbolic=self.hyperbolic, conductivity=self.conductivity, viscosity=self.viscosity)
        res = -1.0
        for first, num in ((0, self.num_owned), (self.first_outside, self.num_outside)):
            if num > 0:
                res = max(res, reduce_max(num * self.ncells, K.inv_dt_kernel, first=first,
                                                  **args))
        return res

    def fluxes(self, dr, Ug, Qg, Sx, Sy, Sz, FL, FR, num_all, dt):
        nf = self.bx ** (self.dim - 1) * (self.bx + 1)
        run(num_all * nf, K.fluxes_kernel, Qg=view(Qg), Sx=view(Sx), Sy=view(Sy), Sz=view(Sz),
                        FL=view(FL), par=self.par, dx=self.dx, border=self.border, walls=self.walls, dr=dr,
                        dim=self.dim, bx=self.bx, so2=self.space_order, hyperbolic=self.hyperbolic,
                        viscosity=self.viscosity, conductivity=self.conductivity, K=self.K, lowmach=self.lowmach,
                        dt=dt)

    def sources(self, Uin, Uout, num_owned, dt):
        for _ in range(self.gravity_slots):
            run(num_owned * self.ncells, K.gravity_kernel, Uin=view(Uin), Uout=view(Uout), par=self.par,
                            ncells=self.ncells, dim=self.dim, dt=dt)

    def relaxations(self, Uold, Unew, num_owned, dt):
        pass

    def refine_flags(self, Ug, Qg, flags, num_owned, level_min, level_max):
        legacy, kind, index, ncomp = self.criterion
        run(num_owned, K.refine_kernel, Ug=view(Ug), Qg=view(Qg), flags=view(flags, np.int32),
                        level=self.level, legacy=legacy, kind=kind, index=index, ncomp=ncomp, level_min=level_min,
                        level_max=level_max, eps_refine=self.eps_refine, eps_coarsen=self.eps_coarsen, bx=self.bx,
                        dim=self.dim)
