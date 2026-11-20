# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The 7 equations model (Baer-Nunziato: two phases, each with its velocity and pressure): its variables (variables) and its parameters (params).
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


def _eos(prefix, name):
    """the stiffened gas param.<prefix>.*: <name>_gamma, _q, _b, _pinf, _Cv, _mu, _eta, _kappa"""
    values = {name + "_" + k: get_real("param", prefix + "." + k, d) for k, d in
              (("gamma", 1.666), ("q", 0.0), ("b", 0.0), ("pinf", 0.0), ("Cv", 1.0), ("mu", 0.0), ("eta", 0.0),
               ("kappa", 0.0))}
    get_real("param", prefix + ".qp", 0.0)
    return values


def params(dim):
    """the parameters of the model (ModelParameters of the kernels, model.py make_params): equations
    of state of the gas and of the liquid, gravity, interface_mode (closure of the interface
    velocity and pressure)"""
    res = _eos("eos_g", "eos_g")
    res.update(_eos("eos_l", "eos_l"))
    res.update({"gravity_" + a: get_real("param", "gravity_" + a, 0.0) for a in AXES})
    res["interface_mode"] = get_int("param", "interface_mode", 1)
    return res
