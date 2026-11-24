# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Regression cases of canoP.

A case is a settings file of settings/ (base), modified by overrides ("section.key": value, the
key may contain dots, as param.eos_g.gamma), run on a uniform mesh of the given cell level (or
an AMR range of levels) up to tmax. The same overrides are applied to the canoP-legacy Lua
settings file of the same name to produce the reference (reference = "legacy"). The reference is
produced by canoP (reference = "canop") for the AMR cases (blocks for canoP, cells for
canoP-legacy) and for the cases where canoP corrects canoP-legacy: outflow (neuman) faces,
gradients of the velocities at the walls (viscosity), velocity relaxation of the 7 equations
model, asymmetric limiters (see README.md).

The second order in time differs: Runge-Kutta 2 for canoP, MUSCL-Hancock for canoP-legacy. The
cases compared with canoP-legacy therefore run with time_order = 1 (forward Euler, with the MUSCL
reconstruction of space_order = 2: the slopes, the fluxes, the boundary conditions and the source
terms are those of canoP-legacy); the cases with time_order = 2 have a reference produced by
canoP.

The cases cover the options of the legacy settings files and the options that no legacy settings
file uses: every hyperbolic flux of every model, every limiter, space/time orders, every boundary
condition, source terms, diffusion fluxes, the interface closures of the 7 equations model,
two-phase states (different equations of state, volume fraction jumps) and 3D.
"""


#: time integration of the cases compared with canoP-legacy (see above)
LEGACY_TIME_ORDER = {"simulation.time_order": 1}


class Case:
    """reference: "legacy" or "canop" (who produces the reference output), None for the physical
    tests (test/physics), which have no reference output"""

    def __init__(self, name, base, level, tmax, overrides=None, dim=2, reference="legacy", tol=1e-8):
        self.name = name
        self.base = base
        # uniform mesh (level) or AMR (min_refine, max_refine)
        self.levels = level if isinstance(level, tuple) else (level, level)
        self.tmax = tmax
        overrides = dict(overrides or {})
        if reference == "legacy":
            assert overrides.get("simulation.time_order", 1) == 1, name + ": time_order of canoP-legacy"
            overrides = dict(LEGACY_TIME_ORDER, **overrides)
        self.overrides = overrides
        self.dim = dim
        self.reference = reference
        self.tol = tol


#: conservative variables of each model, as written by canoP-legacy (vectors not expanded)
CONSERVATIVE = {
    "onephase": ["m", "mE", "mV"],
    "twophase5eq": ["mg", "ml", "mV", "mE", "ag"],
    "twophase7eq": ["mg", "mgVg", "mgEg", "ml", "mlVl", "mlEl", "ag"],
}
VECTORS = {"mV", "mgVg", "mlVl"}

#: two different phases (the legacy mixture test cases use two identical phases)
TWO_PHASE = {
    "param.eos_g.gamma": 1.4,
    "param.eos_l.gamma": 3.0,
    "param.eos_l.pinf": 0.5,
    "param.eos_l.Cv": 2.0,
}

#: reflective walls instead of periodic boundaries (the blast wave reaches the walls)
WALLS = {"amr.periodic_x": 0, "amr.periodic_y": 0, "amr.periodic_z": 0}

#: the pressure relaxation, then the velocity relaxation (twophase7eq)
RELAXATIONS = {"physics.relaxation": "pressure_velocity_relaxation"}

#: two-phase shock tube with a volume fraction jump and a shear (transverse velocity jump), periodic
#: along y (canoP corrects the outflow faces of canoP-legacy, see physics/physics.py)
SHOCK_TUBE_5EQ = dict(
    TWO_PHASE,
    **{
        "amr.periodic_y": 1,
        "riemann_problem.mg_left": 0.8,
        "riemann_problem.ml_left": 0.6,
        "riemann_problem.ag_left": 0.8,
        "riemann_problem.P_left": 1.0,
        "riemann_problem.Vx_left": 0.0,
        "riemann_problem.Vy_left": 0.5,
        "riemann_problem.mg_right": 0.0375,
        "riemann_problem.ml_right": 0.35,
        "riemann_problem.ag_right": 0.3,
        "riemann_problem.P_right": 0.1,
        "riemann_problem.Vx_right": 0.0,
        "riemann_problem.Vy_right": -0.5,
    }
)
SHOCK_TUBE_7EQ = dict(
    TWO_PHASE,
    **{
        "amr.periodic_y": 1,
        "riemann_problem.m_left": 1.0,
        "riemann_problem.ag_left": 0.8,
        "riemann_problem.P_left": 1.0,
        "riemann_problem.Vx_left": 0.0,
        "riemann_problem.Vy_left": 0.5,
        "riemann_problem.m_right": 0.125,
        "riemann_problem.ag_right": 0.3,
        "riemann_problem.P_right": 0.1,
        "riemann_problem.Vx_right": 0.0,
        "riemann_problem.Vy_right": -0.5,
    }
)


def _mono(name):
    return "settings_onephase_" + name


def _b5(name):
    return "settings_twophase5eq_" + name


def _b7(name):
    return "settings_twophase7eq_" + name


CASES = [
    # ---- legacy settings files (time_order = 1 for the cases compared with canoP-legacy)
    Case("onephase_blast", _mono("blast"), 5, 0.1),
    Case("onephase_gresho", _mono("gresho"), 5, 0.01),
    Case("onephase_rarefaction", _mono("rarefaction"), 5, 0.05, {"amr.periodic_y": 1}),
    # diffusion: unlimited compact gradients at the faces, not those of canoP-legacy (reference by
    # canoP, still with time_order = 1)
    Case("onephase_conduction", _mono("conduction"), 5, 0.005, LEGACY_TIME_ORDER, reference="canop"),
    Case("onephase_poiseuille", _mono("poiseuille"), 4, 5.0, reference="canop"),
    Case("onephase_rayleigh_taylor", _mono("rayleigh_taylor"), 4, 1.0),
    # gravity in the stages of the Runge-Kutta scheme
    Case("onephase_rayleigh_taylor_rk2", _mono("rayleigh_taylor"), 4, 1.0, {"simulation.time_order": 2},
         reference="canop"),
    Case("twophase5eq_underwater_explosion", _b5("underwater_explosion"), 5, 1e-4, reference="canop"),
    # the time step includes the inlet state (canoP-legacy: a first time step 75 times too large)
    Case("twophase5eq_jet", _b5("jet"), 5, 1e-3, reference="canop"),
    Case("twophase7eq_underwater_explosion", _b7("underwater_explosion"), 5, 5e-5, reference="canop"),
    Case("twophase7eq_jet", _b7("jet"), 5, 1e-3, reference="canop"),
    # ---- legacy mixture settings files with two different phases
    Case("twophase5eq_blast_two_phase", _b5("blast"), 5, 0.12, dict(TWO_PHASE, **WALLS)),
    Case("twophase5eq_gresho_two_phase", _b5("gresho"), 5, 0.01, TWO_PHASE),
    Case("twophase5eq_rayleigh_taylor_two_phase", _b5("rayleigh_taylor"), 4, 1.0, TWO_PHASE),
    Case("twophase5eq_conduction_two_phase", _b5("conduction"), 5, 0.005,
         dict(TWO_PHASE, **LEGACY_TIME_ORDER, **{"param.eos_l.kappa": 3.0}), reference="canop"),
    # canoP-legacy reads eos_g.eta of this model from param.eosFluid.eta: only eos_l.eta is set
    Case("twophase5eq_poiseuille_two_phase", _b5("poiseuille"), 4, 5.0,
         dict(TWO_PHASE, **{"param.eos_l.mu": 3e-3, "param.eos_l.eta": 1e-3}), reference="canop"),
    # pressure relaxation only: canoP corrects the energy of the velocity relaxation
    Case("twophase7eq_blast_two_phase", _b7("blast"), 5, 0.12,
         dict(TWO_PHASE, **WALLS, **{"physics.relaxation": "pressure_relaxation"})),
    Case("twophase7eq_rayleigh_taylor_two_phase", _b7("rayleigh_taylor"), 4, 1.0,
         dict(TWO_PHASE, **RELAXATIONS), reference="canop"),
    Case("twophase7eq_conduction_two_phase", _b7("conduction"), 5, 0.005,
         dict(TWO_PHASE, **LEGACY_TIME_ORDER, **{"param.eos_l.kappa": 3.0}), reference="canop"),
    Case("twophase7eq_poiseuille_two_phase", _b7("poiseuille"), 4, 5.0,
         dict(TWO_PHASE, **{"param.eos_l.mu": 3e-3, "param.eos_g.eta": 1e-3}), reference="canop"),
    # ---- two-phase shock tubes: every flux of the 5 equations model, every interface closure
    #      of the 7 equations model
    Case("twophase5eq_shock_tube_hllc", _b5("rarefaction"), 5, 0.1,
         dict(SHOCK_TUBE_5EQ, **{"physics.hyperbolic_flux": "hllc"})),
    Case("twophase5eq_shock_tube_allregime", _b5("rarefaction"), 5, 0.1, SHOCK_TUBE_5EQ),
    Case("twophase5eq_shock_tube_lowmach", _b5("rarefaction"), 5, 0.1,
         dict(SHOCK_TUBE_5EQ, **{"param.lowmach_correction_enabled": 1})),
] + [
    Case("twophase7eq_shock_tube_mode%d" % k, _b7("rarefaction"), 5, 0.1,
         dict(SHOCK_TUBE_7EQ, **{"param.interface_mode": k}))
    for k in range(1, 6)
] + [
    # ---- volume fraction transport (Abgrall), without the GRU scheme; the canoP-legacy executable
    #      does not have this initial condition (uncommitted GRU work of canoP-legacy)
    Case("twophase5eq_square_transport", _b5("gru_square"), 5, 0.1, reference="canop"),
    # ---- onephase options on the blast with reflective walls
    Case("onephase_blast_walls", _mono("blast"), 5, 0.15, WALLS),
    Case("onephase_blast_hll", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.hyperbolic_flux": "hll"})),
    Case("onephase_blast_hllc", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.hyperbolic_flux": "hllc"})),
    Case("onephase_blast_rk2", _mono("blast"), 5, 0.15, dict(WALLS, **{"simulation.time_order": 2}),
         reference="canop"),
] + [
    # canoP-legacy limits the slope of a cell with the differences of its faces in the order p4est
    # visits them: the asymmetric limiters (smart, osher) differ from canoP, which always uses
    # (left, right), so their reference is produced by canoP. maxmod and charm are not tested
    # here: they are outside the TVD region and the blast gives NaN after a few steps (with
    # canoP-legacy too); see the unit tests.
    Case("onephase_blast_" + lim, _mono("blast"), 5, 0.15, dict(WALLS, **{"simulation.scalar_limiter": lim}),
         reference="canop" if lim in ("smart", "osher") else "legacy")
    for lim in ("mc", "smart", "superbee", "sweby", "osher")
] + [
    Case("onephase_blast_first_order", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"simulation.space_order": 1, "simulation.time_order": 1})),
    # first order: the canoP-legacy dirichlet ghost cell has no conservative state (NaN slopes)
    Case("onephase_blast_dirichlet", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.boundary_condition": "dirichlet",
                        "simulation.space_order": 1, "simulation.time_order": 1,
                        "dirichlet.face0.m": 1.5, "dirichlet.face0.P": 2.0, "dirichlet.face0.Vx": 0.5,
                        "dirichlet.face3.m": 0.8, "dirichlet.face3.Vx": 0.2})),
    Case("onephase_blast_gravity", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.source": "gravity",
                        "param.gravity_x": 0.3, "param.gravity_y": -1.0})),
    Case("onephase_blast_viscosity", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.diffusion_flux": "viscosity",
                        "param.eosFluid.mu": 0.01, "param.eosFluid.eta": 0.005}), reference="canop"),
    Case("onephase_blast_conductivity", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"physics.diffusion_flux": "conductivity", "param.eosFluid.kappa": 0.02}),
         reference="canop"),
    Case("onephase_gresho_noslip", _mono("gresho"), 5, 0.01,
         dict(WALLS, **{"physics.boundary_condition": "noslip",
                        "physics.diffusion_flux": "viscosity", "param.eosFluid.mu": 0.01}),
         reference="canop"),
    Case("onephase_conduction_first_order", _mono("conduction"), 5, 0.005,
         {"simulation.space_order": 1, "simulation.time_order": 1}, reference="canop"),
    # ---- 3D
    Case("onephase_blast_walls_3d", _mono("blast"), 4, 0.15, WALLS, dim=3),
    Case("onephase_poiseuille_3d", _mono("poiseuille"), 4, 5.0, dim=3, reference="canop"),
    Case("twophase5eq_blast_two_phase_3d", _b5("blast"), 4, 0.12, dict(TWO_PHASE, **WALLS), dim=3),
    Case("twophase7eq_jet_3d", _b7("jet"), 4, 1e-3, dim=3, reference="canop"),
    # ---- AMR (reference produced by canoP)
    Case("twophase5eq_blast_amr", _b5("blast"), (4, 6), 0.05, reference="canop"),
    Case("twophase5eq_square_transport_amr", _b5("gru_square"), (4, 6), 0.1, reference="canop"),
    Case("twophase7eq_jet_amr", _b7("jet"), (4, 6), 1e-3, reference="canop"),
    Case("onephase_blast_amr_3d", _mono("blast"), (3, 4), 0.05, dim=3, reference="canop"),
    # refinement criterion on a primitive variable (not in canoP-legacy)
    Case("onephase_blast_amr_pressure", _mono("blast"), (4, 6), 0.05,
         {"physics.refine_condition": "P_gradient"}, reference="canop"),
]

CASES_BY_NAME = {c.name: c for c in CASES}
assert len(CASES_BY_NAME) == len(CASES), "duplicated case names"


if __name__ == "__main__":
    # used by test/CMakeLists.txt: "name:dim" of every case
    print(" ".join("%s:%d" % (c.name, c.dim) for c in CASES))
