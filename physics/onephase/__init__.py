# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The onephase model (single phase Euler / Navier-Stokes): its variables (variables) and its parameters (params).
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
    return {"conservative": ["m", "mE"] + ["mV_" + a for a in axes],
            "primitive": ["m", "P", "T"] + ["V_" + a for a in axes],
            "derived": [],
            "nonconservative": False}


def params(dim):
    """the parameters of the model (ModelParameters of the kernels, model.py make_params): equation
    of state (eosFluid), gravity, K and low Mach correction of the all-regime flux"""
    res = {}

    res["eos_gamma"] = get_real("param", "eosFluid.gamma", 1.666)
    res["eos_q"] = get_real("param", "eosFluid.q", 0.0)
    res["eos_b"] = get_real("param", "eosFluid.b", 0.0)
    res["eos_pinf"] = get_real("param", "eosFluid.pinf", 0.0)
    res["eos_Cv"] = get_real("param", "eosFluid.Cv", 1.0)
    res["eos_mu"] = get_real("param", "eosFluid.mu", 0.0)
    res["eos_eta"] = get_real("param", "eosFluid.eta", 0.0)
    res["eos_kappa"] = get_real("param", "eosFluid.kappa", 0.0)
    get_real("param", "eosFluid.qp", 0.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["lowmach"] = get_int("param", "lowmach_correction_enabled", 0)
    res["K"] = get_real("param", "K", 1.1)

    return res
