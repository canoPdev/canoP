# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The 7 equations model (Baer-Nunziato: two phases, each with its velocity and pressure): its
variables (variables) and its parameters (params).
The physics is in model.py and the options of the input file are the files of the directories
initial_conditions, boundary_conditions, refine_conditions, hyperbolic_fluxes, diffusion_fluxes,
sources, relaxations.
"""
from physics.common import AXES, get_int, get_real


def variables(dim):
    """the variables of the model: conservative and primitive (arrays of canoP, in this order, names
    of the outputs and checkpoints), derived output fields (derived_field of model.py), and whether
    the left and right fluxes of a face differ (non-conservative products)"""
    axes = AXES[:dim]
    return {"conservative": ["mg"] + ["mgVg_" + a for a in axes] + ["mgEg", "ml"] + ["mlVl_" + a for a in axes]
                            + ["mlEl", "ag"],
            "primitive": ["mg"] + ["Vg_" + a for a in axes] + ["Pg", "Tg", "ml"] + ["Vl_" + a for a in axes]
                         + ["Pl", "Tl", "ag"],
            "derived": [],
            "nonconservative": True}


def params(dim):
    """the parameters of the model (ModelParameters of the kernels, model.py make_params): equations
    of state of the gas and of the liquid, gravity, interface_mode (closure of the interface
    velocity and pressure)"""
    res = {}

    res["eos_g_gamma"] = get_real("param", "eos_g.gamma", 1.666)
    res["eos_g_q"] = get_real("param", "eos_g.q", 0.0)
    res["eos_g_b"] = get_real("param", "eos_g.b", 0.0)
    res["eos_g_pinf"] = get_real("param", "eos_g.pinf", 0.0)
    res["eos_g_Cv"] = get_real("param", "eos_g.Cv", 1.0)
    res["eos_g_mu"] = get_real("param", "eos_g.mu", 0.0)
    res["eos_g_eta"] = get_real("param", "eos_g.eta", 0.0)
    res["eos_g_kappa"] = get_real("param", "eos_g.kappa", 0.0)
    get_real("param", "eos_g.qp", 0.0)

    res["eos_l_gamma"] = get_real("param", "eos_l.gamma", 1.666)
    res["eos_l_q"] = get_real("param", "eos_l.q", 0.0)
    res["eos_l_b"] = get_real("param", "eos_l.b", 0.0)
    res["eos_l_pinf"] = get_real("param", "eos_l.pinf", 0.0)
    res["eos_l_Cv"] = get_real("param", "eos_l.Cv", 1.0)
    res["eos_l_mu"] = get_real("param", "eos_l.mu", 0.0)
    res["eos_l_eta"] = get_real("param", "eos_l.eta", 0.0)
    res["eos_l_kappa"] = get_real("param", "eos_l.kappa", 0.0)
    get_real("param", "eos_l.qp", 0.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["interface_mode"] = get_int("param", "interface_mode", 1)

    return res
