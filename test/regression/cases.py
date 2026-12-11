# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Regression cases of canoP.

A case is a settings file of settings/ (base) modified by overrides ("section.key": value; the key
may contain dots, as in param.eos_g.gamma), run on a uniform mesh of the given cell level (or on
an AMR range of levels) up to tmax, and compared with its reference output references/<name>.h5.

The cases with reference = "legacy" are compared with reference outputs of canoP 2.x, the
previous C++ implementation of the physics, run on its input file of the same name with the same
overrides. Its second order time integration differs (MUSCL-Hancock), so these cases run with
time_order = 1 (forward Euler, with the MUSCL reconstruction when space_order = 2). The reference
outputs of the cases with reference = "canop" are produced by canoP: AMR cases, time_order = 2,
and the options whose results differ from canoP 2.x (see README.md).

The cases cover every hyperbolic flux of every model, every limiter, the space and time orders,
every boundary condition, the source terms, the diffusion fluxes, the interface closures of the
7-equation model, two-phase states (different equations of state, volume fraction jumps), 3D and
AMR. The cases of the model particleflow cover its initial, boundary and refinement conditions, its
relaxations and its option energy_preserving; their references are produced by canoP (see
README.md).
"""


#: time integration of the cases with reference = "legacy" (see above)
LEGACY_TIME_ORDER = {"simulation.time_order": 1}


class Case:
    """A regression case.

    name: name of the case and of its reference output; base: settings file of settings/ (without
    .ini); level: cell level of a uniform mesh, or (min_refine, max_refine) for AMR; tmax: final
    time; overrides: {"section.key": value}; dim: 2 or 3; reference: "legacy" or "canop", the
    origin of the reference output (see the module docstring), None for the tests of test/physics,
    which have no reference output; tol: relative tolerance of the comparison.
    """

    def __init__(self, name, base, level, tmax, overrides=None, dim=2, reference="legacy", tol=1e-8):
        self.name = name
        self.base = base
        # uniform mesh (level) or AMR (min_refine, max_refine)
        self.levels = level if isinstance(level, tuple) else (level, level)
        self.tmax = tmax
        overrides = dict(overrides or {})
        if reference == "legacy":
            assert overrides.get("simulation.time_order", 1) == 1, name + ": time_order of canoP 2.x"
            overrides = dict(LEGACY_TIME_ORDER, **overrides)
        self.overrides = overrides
        self.dim = dim
        self.reference = reference
        self.tol = tol


#: conservative variables of each model, compared with the reference output (vectors and tensors
#: not expanded)
CONSERVATIVE = {
    "onephase": ["m", "mE", "mV"],
    "twophase5eq": ["mg", "ml", "mV", "mE", "ag"],
    "twophase7eq": ["mg", "mgVg", "mgEg", "ml", "mlVl", "mlEl", "ag"],
    "porousflow": ["em", "emE", "emV", "eps"],
    "particleflow": ["M0", "M1", "M2", "M3", "Uf"],
}
#: vectors: one component per direction (mV_x, mV_y)
VECTORS = {"mV", "mgVg", "mlVl", "emV", "M1", "M3", "Uf"}
#: symmetric tensors, stored as their lower triangle (M2_xx, M2_xy, M2_yy in 2D)
SYM_TENSORS = {"M2"}

#: two different phases (the two-phase settings files use two identical phases)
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
#: along y (test/physics/physics.py checks the outflow faces)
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


# settings files of settings/ of each model
def _mono(name):
    return "settings_onephase_" + name


def _b5(name):
    return "settings_twophase5eq_" + name


def _b7(name):
    return "settings_twophase7eq_" + name


def _pf(name):
    return "settings_porousflow_" + name


#: porous shock tube with porosities 0.8 and 0.5 and a transverse velocity, periodic along y
POROUS_TUBE = {
    "amr.periodic_y": 1,
    "riemann_problem.eps_left": 0.8,
    "riemann_problem.Vx_left": 0.3,
    "riemann_problem.Vy_left": 0.2,
    "riemann_problem.Vy_right": -0.1,
}
#: Darcy-Forchheimer drag in the flux and as a relaxation after the time step
DARCY = {"param.darcy_correction_enabled": 1, "physics.relaxation": "darcy", "param.eosFluid.mu": 0.001,
         "param.eosFluid.rp_2C": 10000.0}
#: the drag as a source at each stage, as in canoP 2.x
DARCY_SOURCE = dict(DARCY, **{"physics.relaxation": "none", "physics.source": "darcy"})


def _qmom(name):
    return "settings_particleflow_" + name


#: Taylor-Green vortices with tau = 1: the particles cross the vortices, two-node states from t ~ 0.75
PF_CROSSING = {"param.tau": 1.0}


CASES = [
    # ---- the settings files of settings/
    Case("onephase_blast", _mono("blast"), 5, 0.1),
    Case("onephase_gresho", _mono("gresho"), 5, 0.01),
    Case("onephase_rarefaction", _mono("rarefaction"), 5, 0.05, {"amr.periodic_y": 1}),
    # diffusion: unlimited compact gradients at the faces (reference by canoP, time_order = 1)
    Case("onephase_conduction", _mono("conduction"), 5, 0.005, LEGACY_TIME_ORDER, reference="canop"),
    Case("onephase_poiseuille", _mono("poiseuille"), 4, 5.0, reference="canop"),
    Case("onephase_rayleigh_taylor", _mono("rayleigh_taylor"), 4, 1.0),
    # gravity in the stages of the Runge-Kutta scheme
    Case("onephase_rayleigh_taylor_rk2", _mono("rayleigh_taylor"), 4, 1.0, {"simulation.time_order": 2},
         reference="canop"),
    Case("twophase5eq_underwater_explosion", _b5("underwater_explosion"), 5, 1e-4, reference="canop"),
    # the time step includes the inlet state (boundary condition)
    Case("twophase5eq_jet", _b5("jet"), 5, 1e-3, reference="canop"),
    Case("twophase7eq_underwater_explosion", _b7("underwater_explosion"), 5, 5e-5, reference="canop"),
    Case("twophase7eq_jet", _b7("jet"), 5, 1e-3, reference="canop"),
    # ---- two-phase settings files with two different phases
    Case("twophase5eq_blast_two_phase", _b5("blast"), 5, 0.12, dict(TWO_PHASE, **WALLS)),
    Case("twophase5eq_gresho_two_phase", _b5("gresho"), 5, 0.01, TWO_PHASE),
    Case("twophase5eq_rayleigh_taylor_two_phase", _b5("rayleigh_taylor"), 4, 1.0, TWO_PHASE),
    Case("twophase5eq_conduction_two_phase", _b5("conduction"), 5, 0.005,
         dict(TWO_PHASE, **LEGACY_TIME_ORDER, **{"param.eos_l.kappa": 3.0}), reference="canop"),
    # bulk viscosity of the liquid only
    Case("twophase5eq_poiseuille_two_phase", _b5("poiseuille"), 4, 5.0,
         dict(TWO_PHASE, **{"param.eos_l.mu": 3e-3, "param.eos_l.eta": 1e-3}), reference="canop"),
    # pressure relaxation only: the velocity relaxation is tested with a reference by canoP
    Case("twophase7eq_blast_two_phase", _b7("blast"), 5, 0.12,
         dict(TWO_PHASE, **WALLS, **{"physics.relaxation": "pressure_relaxation"})),
    Case("twophase7eq_rayleigh_taylor_two_phase", _b7("rayleigh_taylor"), 4, 1.0,
         dict(TWO_PHASE, **RELAXATIONS), reference="canop"),
    Case("twophase7eq_conduction_two_phase", _b7("conduction"), 5, 0.005,
         dict(TWO_PHASE, **LEGACY_TIME_ORDER, **{"param.eos_l.kappa": 3.0}), reference="canop"),
    Case("twophase7eq_poiseuille_two_phase", _b7("poiseuille"), 4, 5.0,
         dict(TWO_PHASE, **{"param.eos_l.mu": 3e-3, "param.eos_g.eta": 1e-3}), reference="canop"),
    # ---- two-phase shock tubes: every flux of the 5-equation model, every interface closure
    #      of the 7-equation model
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
    # ---- volume fraction transport (Abgrall), without the GRU scheme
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
    # the asymmetric limiters (smart, osher) have a reference by canoP, which always limits with the
    # (left, right) differences. maxmod and charm, outside the TVD region, give NaN on the blast
    # after a few steps: only the unit tests cover them.
    Case("onephase_blast_" + lim, _mono("blast"), 5, 0.15, dict(WALLS, **{"simulation.scalar_limiter": lim}),
         reference="canop" if lim in ("smart", "osher") else "legacy")
    for lim in ("mc", "smart", "superbee", "sweby", "osher")
] + [
    Case("onephase_blast_first_order", _mono("blast"), 5, 0.15,
         dict(WALLS, **{"simulation.space_order": 1, "simulation.time_order": 1})),
    # first order: no reference output at second order (NaN slopes next to the dirichlet faces)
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
    # refinement criterion on a primitive variable
    Case("onephase_blast_amr_pressure", _mono("blast"), (4, 6), 0.05,
         {"physics.refine_condition": "P_gradient"}, reference="canop"),
] + [
    # ---- porousflow. The hyperbolic flux, the Darcy correction, the low Mach corrections and the
    #      sources match canoP 2.x (porousfluid of the branch 38-correct-diffusion-flux-discretization-SEL,
    #      with the porosities eps_left, eps_right in its riemann_problem) to 1e-14 on these shock
    #      tubes at time_order = 1, the drag being the source darcy; the references are by canoP.
    Case("porousflow_riemann_problem", _pf("riemann_problem"), 5, 0.1, POROUS_TUBE, reference="canop"),
    Case("porousflow_riemann_problem_first_order", _pf("riemann_problem"), 5, 0.1,
         dict(POROUS_TUBE, **{"simulation.space_order": 1, "simulation.time_order": 1}), reference="canop"),
    Case("porousflow_riemann_problem_darcy", _pf("riemann_problem"), 5, 0.1, dict(POROUS_TUBE, **DARCY),
         reference="canop"),
    Case("porousflow_riemann_problem_darcy_source", _pf("riemann_problem"), 5, 0.1,
         dict(POROUS_TUBE, **DARCY_SOURCE, **{"simulation.time_order": 1}), reference="canop"),
] + [
    Case("porousflow_riemann_problem_darcy_lowmach%d" % k, _pf("riemann_problem"), 5, 0.1,
         dict(POROUS_TUBE, **DARCY, **{"param.lowmach_correction_enabled": 1, "param.lowmach_correction_scheme": k}),
         reference="canop")
    for k in (1, 2, 3)
] + [
    Case("porousflow_riemann_problem_walls_gravity", _pf("riemann_problem"), 5, 0.15,
         dict(POROUS_TUBE, **WALLS, **{"physics.boundary_condition": "noslip", "physics.source": "gravity",
                                       "param.gravity_x": -1.0, "param.gravity_y": 0.5,
                                       "physics.diffusion_flux": "conductivity", "param.eosFluid.kappa": 0.001}),
         reference="canop"),
    Case("porousflow_riemann_problem_dirichlet", _pf("riemann_problem"), 5, 0.1,
         dict(POROUS_TUBE, **WALLS, **{"physics.boundary_condition": "dirichlet",
                                       "simulation.space_order": 1, "simulation.time_order": 1,
                                       "dirichlet.face0.m": 1.2, "dirichlet.face0.P": 1.5, "dirichlet.face0.Vx": 0.4,
                                       "dirichlet.face0.eps": 0.8, "dirichlet.face1.m": 0.125,
                                       "dirichlet.face1.P": 0.1, "dirichlet.face1.eps": 0.5,
                                       "dirichlet.face2.eps": 0.8, "dirichlet.face3.eps": 0.8}),
         reference="canop"),
    Case("porousflow_poiseuille", _pf("poiseuille"), 4, 2.0, reference="canop"),
    Case("porousflow_beavers_joseph", _pf("beavers_joseph"), 4, 1.0, reference="canop"),
    Case("porousflow_backward_facing_step", _pf("backward_facing_step"), 3, 1.0, reference="canop"),
    Case("porousflow_plug_flow", _pf("poiseuille"), 4, 0.5,
         {"physics.initial_condition": "plug_flow", "physics.boundary_condition": "plug_flow",
          "plug_flow.m0": 0.2, "plug_flow.P0": 1.0, "plug_flow.Vx_in": 0.05}, reference="canop"),
    Case("porousflow_flow_around_cylinder", _pf("backward_facing_step"), 4, 0.5,
         {"amr.ntree_x": 4, "amr.ltree": 1, "physics.initial_condition": "flow_around_cylinder",
          "physics.boundary_condition": "flow_around_cylinder", "flow_around_cylinder.x_c": 1.0,
          "flow_around_cylinder.y_c": 0.5, "flow_around_cylinder.radius": 0.2}, reference="canop"),
    Case("porousflow_riemann_problem_amr", _pf("riemann_problem"), (3, 6), 0.1,
         dict(POROUS_TUBE, **DARCY, **{"simulation.time_order": 2, "physics.refine_condition": "any_gradient"}),
         reference="canop"),
    Case("porousflow_riemann_problem_3d", _pf("riemann_problem"), 4, 0.1, dict(POROUS_TUBE, **DARCY,
         **{"amr.periodic_z": 1, "riemann_problem.Vz_left": 0.1}), dim=3, reference="canop"),
    Case("porousflow_poiseuille_amr", _pf("poiseuille"), (3, 5), 1.0,
         {"physics.refine_condition": "eps_gradient"}, reference="canop"),
    # ---- particleflow: the moments of a spray closed on two velocity nodes (reference produced by
    #      canoP, see README.md)
    # drag towards the Taylor-Green vortices (tau = 0.1), periodic, second order
    Case("particleflow_taylor_green", _qmom("taylor_green"), 5, 1.0, reference="canop"),
    # tau = 1: two-node states where the particles cross; first order; energy-preserving inversion
    Case("particleflow_taylor_green_crossing", _qmom("taylor_green"), 5, 1.5, PF_CROSSING, reference="canop"),
    Case("particleflow_taylor_green_first_order", _qmom("taylor_green"), 5, 1.5,
         dict(PF_CROSSING, **{"simulation.space_order": 1, "simulation.time_order": 1}), reference="canop"),
    Case("particleflow_taylor_green_energy_preserving", _qmom("taylor_green"), 5, 1.5,
         dict(PF_CROSSING, **{"param.energy_preserving": 1}), reference="canop"),
    # free particles crossing at the centre (reprojection alone), outflow faces
    Case("particleflow_focusing_ring", _qmom("focusing_ring"), 4, 0.6, reference="canop"),
    # walls (specular reflection) and the gravity alone
    Case("particleflow_focusing_ring_walls_gravity", _qmom("focusing_ring"), 4, 0.6,
         {"physics.boundary_condition": "reflective", "physics.relaxation": "gravity",
          "param.gravity_x": 0.5, "param.gravity_y": -2.0}, reference="canop"),
    # particles at rest in a carrier flow in solid rotation, walls
    Case("particleflow_rotational_channel", _qmom("focusing_ring"), 4, 0.5,
         {"physics.initial_condition": "rotational_channel", "physics.boundary_condition": "reflective",
          "physics.relaxation": "drag", "param.tau": 0.2, "param.cfl_velocity": 1.5,
          "rotational_channel.radius": 0.4}, reference="canop"),
    # two jets through xmin crossing in a converging carrier flow with a background of particles,
    # drag and BGK relaxation
    Case("particleflow_confining_channel", _qmom("focusing_ring"), 4, 0.8,
         {"physics.initial_condition": "confining_channel", "physics.boundary_condition": "left_inlet",
          "physics.relaxation": "drag_bgk", "param.tau": 0.5, "param.tau_BGK": 0.3, "param.cfl_velocity": 1.0,
          "confining_channel.rho": 0.5, "left_inlet.rho": 0.5,
          "left_inlet.y1_c": 1.3, "left_inlet.radius1": 0.1, "left_inlet.v1y_in": -0.5,
          "left_inlet.y2_c": 0.7, "left_inlet.radius2": 0.1, "left_inlet.v2y_in": 0.5}, reference="canop"),
    # AMR: two crossing jets in vacuum; two annular jets with the gravity, drag and BGK relaxation
    Case("particleflow_jet_crossing_amr", _qmom("jet_crossing"), (4, 6), 0.6, reference="canop"),
    Case("particleflow_top_inlet_amr", _qmom("jet_crossing"), (4, 6), 0.6,
         {"physics.boundary_condition": "top_inlet", "physics.refine_condition": "any_gradient",
          "physics.relaxation": "drag_bgk", "param.tau": 0.5, "param.tau_BGK": 0.2, "param.gravity_y": -1.0},
         reference="canop"),
    # 3D: two annular jets (two-node states in 3D); jets in a uniform carrier flow with a background
    Case("particleflow_top_inlet_3d", _qmom("jet_crossing"), 4, 0.6,
         {"physics.boundary_condition": "top_inlet", "physics.relaxation": "drag", "param.tau": 0.5},
         dim=3, reference="canop"),
    Case("particleflow_straight_channel_3d", _qmom("jet_crossing"), 4, 0.5,
         {"physics.initial_condition": "straight_channel", "physics.boundary_condition": "left_inlet",
          "physics.relaxation": "drag", "param.tau": 0.2, "straight_channel.rho": 0.5, "left_inlet.rho": 0.5,
          "left_inlet.y1_c": 0.7, "left_inlet.z1_c": 0.5, "left_inlet.radius1": 0.1,
          "left_inlet.y2_c": 0.3, "left_inlet.z2_c": 0.5, "left_inlet.radius2": 0.1}, dim=3, reference="canop"),
]

CASES_BY_NAME = {c.name: c for c in CASES}
assert len(CASES_BY_NAME) == len(CASES), "duplicated case names"


if __name__ == "__main__":
    # used by test/CMakeLists.txt: "name:dim" of every case
    print(" ".join("%s:%d" % (c.name, c.dim) for c in CASES))
