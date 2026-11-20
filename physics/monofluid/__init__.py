# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The monofluid model (single phase Euler / Navier-Stokes): its variables (variables) and its parameters (params).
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


def _eos(prefix, name):
    """the stiffened gas param.<prefix>.*: <name>_gamma, _q, _b, _pinf, _Cv, _mu, _eta, _kappa"""
    values = {name + "_" + k: get_real("param", prefix + "." + k, d) for k, d in
              (("gamma", 1.666), ("q", 0.0), ("b", 0.0), ("pinf", 0.0), ("Cv", 1.0), ("mu", 0.0), ("eta", 0.0),
               ("kappa", 0.0))}
    get_real("param", prefix + ".qp", 0.0)
    return values


def params(dim):
    """the parameters of the model (ModelParameters of the kernels, model.py make_params): equation
    of state (eosFluid), gravity, K and low Mach correction of the all-regime flux"""
    res = _eos("eosFluid", "eos")
    res.update({"gravity_" + a: get_real("param", "gravity_" + a, 0.0) for a in AXES})
    res["lowmach"] = get_int("param", "lowmach_correction_enabled", 0)
    res["K"] = get_real("param", "K", 1.1)
    return res
