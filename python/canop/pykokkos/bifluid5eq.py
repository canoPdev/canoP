# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physics of the 5 equations model with pykokkos (host side): parameters of the run, with the names
and default values of the C++ code (src/models/Bifluid5eq.h, src/init/Bifluid5eqProblems.h,
src/init/BoundaryConditions.h), and launch of the kernels of bifluid5eq_kernels.py."""
import numpy as np
import pykokkos as pk

from canop.pykokkos import bifluid5eq_kernels as K
from canop.pykokkos.common import (BOUNDARY_CONDITIONS, DIFFUSION_FLUXES, HYPERBOLIC_FLUXES, SOURCE_TERMS,
                                   PhysicsBase, from_name, get_int, get_real, get_string, params_view, reduce_max,
                                   run, view,
                                   wall_kind)

AXES = "xyz"
PROBLEMS = ["riemann_problem", "blast", "gresho", "rayleigh_taylor", "poiseuille", "conduction",
            "underwater_explosion", "jet", "square_transport"]
EOS_KEYS = (("gamma", 1.666), ("q", 0.0), ("b", 0.0), ("pinf", 0.0), ("Cv", 1.0), ("mu", 0.0), ("eta", 0.0),
            ("kappa", 0.0))


def _eos(prefix):
    values = [get_real("param", prefix + "." + k, d) for k, d in EOS_KEYS]
    get_real("param", prefix + ".qp", 0.0)
    return values


def _state(section, suffix, defaults):
    """mg, ml, ag, P"""
    return [get_real(section, k + suffix, d) for k, d in zip(("mg", "ml", "ag", "P"), defaults)]


class Physics(PhysicsBase):
    def __init__(self, dim, bx, xmin, length, periodic, scaling):
        super().__init__(dim, bx, xmin, length, periodic, scaling)
        # model (Bifluid5eq::Params)
        self.gravity = [get_real("param", "gravity_" + a, 0.0) for a in AXES]
        self.lowmach = get_int("param", "lowmach_correction_enabled", 0)
        get_real("param", "K", 1.1)
        self.par = params_view(_eos("eos_g") + _eos("eos_l") + self.gravity)

        # numerical options
        self.space_order = get_int("simulation", "space_order", 1)
        self.hyperbolic = from_name(HYPERBOLIC_FLUXES, get_string("callback", "hydrodynamics_flux", "none"),
                                    "callback.hydrodynamics_flux")
        if self.hyperbolic == HYPERBOLIC_FLUXES["hll_enabled"]:
            raise ValueError("callback.hydrodynamics_flux = hll_enabled is not available for the model bifluid5eq")
        self.viscosity = from_name(DIFFUSION_FLUXES, get_string("callback", "viscosity_flux", "none"),
                                   "callback.viscosity_flux")
        self.conductivity = from_name(DIFFUSION_FLUXES, get_string("callback", "conductivity_flux", "none"),
                                      "callback.conductivity_flux")
        slots = [from_name(SOURCE_TERMS, get_string("callback", key, "none"), "callback." + key)
                 for key in ("gravity_term", "pressure_relaxation_term", "velocity_relaxation_term")]
        if any(s in (SOURCE_TERMS["pressure_relaxation_enabled"], SOURCE_TERMS["velocity_relaxation_enabled"])
               for s in slots):
            raise ValueError("the relaxations are not available for the model bifluid5eq")
        self.gravity_slots = sum(1 for s in slots if s == SOURCE_TERMS["gravity_enabled"])

        # initial condition
        name = get_string("callback", "initial_condition", "none")
        if name not in PROBLEMS:
            raise ValueError("callback.initial_condition = %s is not available for the model bifluid5eq with pykokkos "
                             "(valid values: %s)" % (name, ", ".join(PROBLEMS)))
        self.problem = PROBLEMS.index(name)
        self.ppar = params_view(self._problem_params(name))

        # boundary conditions
        bc_name = get_string("callback", "boundary_condition", "neuman")
        self.bc = from_name(BOUNDARY_CONDITIONS, bc_name, "callback.boundary_condition")
        bpar = [0.0] * 56
        if bc_name == "dirichlet":
            for f in range(6):
                fs = "face%d." % f
                bpar[7 * f: 7 * f + 7] = \
                    [get_real("dirichlet", fs + k, d) for k, d in (("mg", 1.0), ("ml", 0.0), ("ag", 0.0), ("P", 1.0))] + \
                    [get_real("dirichlet", fs + "V" + AXES[d], 0.0) if d < dim else 0.0 for d in range(3)]
        if bc_name == "poiseuille":
            bpar[42] = get_real("poiseuille", "P0", 0.0240096)
            bpar[43] = get_real("poiseuille", "gradP", -8E-6)
        self.jet_face = -1
        if bc_name == "jet":
            jet = self._jet_params()
            bpar[44:51] = jet["in"]
            self.jet_face = jet["face"]
            bpar[51] = float(jet["face"])
            bpar[52:55] = jet["xc"]
            bpar[55] = jet["radius"]
        self.bpar = params_view(bpar)
        self.walls = pk.array(np.array([wall_kind(self.bc, f, self.jet_face, periodic) for f in range(6)],
                                       dtype=np.int32))

        # refinement criterion
        self.criterion = self._criterion(get_string("callback", "refine_condition", "any_gradient"))
        self.eps_refine = get_real("amr", "epsilon_refine", 0.01)
        self.eps_coarsen = get_real("amr", "epsilon_coarsen", 0.001)

    # ---- parameters
    def _velocity(self, section, suffix):
        return [get_real(section, "V%s%s" % (AXES[d], suffix), 0.0) if d < self.dim else 0.0 for d in range(3)]

    def _jet_params(self):
        return {"out": _state("jet", "_out", (856.2, 0.0, 1.0, 1.0E5)),
                "in": _state("jet", "_in", (0.0, 170.65, 0.0, 1.8E7)) + self._velocity("jet", "_in"),
                "face": get_int("jet", "face", 0),
                "xc": [get_real("jet", "x_c", 0.0), get_real("jet", "y_c", 0.5), get_real("jet", "z_c", 0.5)],
                "radius": get_real("jet", "radius", 0.02)}

    def _problem_params(self, name):
        if name == "riemann_problem":
            p = [get_real(name, "x0", 0.5)]
            for side in ("_left", "_right"):
                p += _state(name, side, (1.0, 1.0, 0.5, 1.0)) + self._velocity(name, side)
            return p
        if name == "blast":
            return [get_real(name, a + "_c", 0.5) for a in AXES] + [
                get_real(name, "radius", 0.25), get_real(name, "m_in", 1.0), get_real(name, "P_in", 10.0),
                get_real(name, "m_out", 1.2), get_real(name, "P_out", 1.0)]
        if name == "gresho":
            return [get_real(name, "x_c", 0.5), get_real(name, "y_c", 0.5), get_real(name, "m", 1.0),
                    get_real(name, "mach", 0.01)]
        if name == "rayleigh_taylor":
            if get_int(name, "randomEnabled", 0):
                raise ValueError("rayleigh_taylor.randomEnabled = 1 is not available with pykokkos")
            p = [get_real(name, "m_down", 1.0), get_real(name, "m_up", 2.0), get_real("param", "gravity_x", -0.1),
                 get_real(name, "x0", 1.5), get_real(name, "P0", 1.0), get_real(name, "amplitude", 0.01),
                 float(get_int(name, "perturb_mode", 1)), get_real(name, "perturb_width", 0.05)]
            get_int(name, "rand_seed", 12)
            return p
        if name == "poiseuille":
            return [get_real(name, "m0", 1.0), get_real(name, "P0", 0.0240096), get_real(name, "gradP", -8E-6)]
        if name == "conduction":
            return [get_real(name, a + "_c", 0.5) for a in AXES] + [
                get_real(name, "radius", 0.1), get_real(name, "m_c", 1.0), get_real(name, "P_c", 100.0),
                get_real(name, "m_out", 1.0), get_real(name, "P_out", 1.0)]
        if name == "underwater_explosion":
            uw = name
            return [get_real(uw, "x_c", 0.5), get_real(uw, "y_c", 0.375), get_real(uw, "z_c", 0.5),
                    get_real(uw, "radius", 0.05), get_real(uw, "y0", 0.5)] + \
                _state(uw, "_up", (1.27, 0.0, 1.0, 1.0E5)) + _state(uw, "_down", (0.0, 1.0E3, 0.0, 1.0E5)) + \
                _state(uw, "_in", (1.27E3, 0.0, 1.0, 8.29E8))
        if name == "jet":
            return self._jet_params()["out"]
        # square_transport
        sq = name
        return [get_real(sq, a + "min", 0.2) for a in AXES] + [get_real(sq, a + "max", 0.5) for a in AXES] + [
            get_real(sq, "m_in", 2.0), get_real(sq, "m_out", 1.0), get_real(sq, "P", 10.0),
            get_real(sq, "Vx", 0.5), get_real(sq, "Vy", 0.25), get_real(sq, "Vz", 0.0)]

    def _criterion(self, name):
        """(legacy id, kind 0 cons / 1 prim / 2 yg, index, number of components)"""
        legacy = ["ag_gradient", "m_gradient", "mg_gradient", "ml_gradient", "mV_gradient", "mE_gradient",
                  "any_gradient"]
        if name in legacy:
            return (legacy.index(name), 0, 0, 1)
        variables = {"P_gradient": (1, 2, 1), "T_gradient": (1, 3, 1), "V_gradient": (1, 5, self.dim),
                     "yg_gradient": (2, 0, 1)}
        if name not in variables:
            raise ValueError("callback.refine_condition = %s is not available for the model bifluid5eq (valid values: "
                             "%s)" % (name, ", ".join(legacy + list(variables))))
        kind, index, ncomp = variables[name]
        return (-1, kind, index, ncomp)

    # ---- kernels
    def refine_needs_primitive(self):
        return self.criterion[0] < 0 and self.criterion[1] != 0

    def initial_condition(self, U, num_owned):
        run(num_owned * self.ncells, K.initial_condition_kernel, U=view(U), centers=self.centers,
                        par=self.par, ppar=self.ppar, domain=self.domain, problem=self.problem, ncells=self.ncells,
                        dim=self.dim)

    def fill_boundaries(self, U):
        if self.num_outside > 0:
            run(self.num_outside * self.ncells, K.boundary_kernel, U=view(U), centers=self.centers,
                            dx=self.dx, bc_in=self.bc_in, bc_faces=self.bc_faces, par=self.par, bpar=self.bpar,
                            domain=self.domain, bc=self.bc, jet_face=self.jet_face, first_out=self.first_outside,
                            bx=self.bx, dim=self.dim)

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
        run(num_all * nf, K.fluxes_kernel, Ug=view(Ug), Qg=view(Qg), Sx=view(Sx), Sy=view(Sy),
                        Sz=view(Sz), FL=view(FL), FR=view(FR), centers=self.centers, par=self.par, bpar=self.bpar,
                        dx=self.dx, border=self.border, walls=self.walls, dr=dr, dim=self.dim, bx=self.bx,
                        so2=self.space_order, hyperbolic=self.hyperbolic, viscosity=self.viscosity,
                        conductivity=self.conductivity, lowmach=self.lowmach, dt=dt)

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
