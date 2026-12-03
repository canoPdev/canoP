# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Model porousflow: compressible flow of a fluid in a porous medium of porosity eps(x).

Equations, for the porosity eps (fixed in time), the density m, the velocity V (intrinsic: that of
the fluid in the pores), the pressure P, the specific total energy E and the gravity g::

    d_t (eps m)      + div(eps m V)                           = 0
    d_t (eps m V)    + div(eps m V V - eps tau) + eps grad P  = eps m g + D
    d_t (eps m E)    + div(eps (m E + P) V - eps tau V + eps Q) = eps m g.V
    d_t eps                                                   = 0

with the viscous stress tau and the heat flux ``Q = -kappa grad T`` of the diffusion fluxes. The
pressure term ``eps grad P`` is a non-conservative product: the left and right fluxes of a face
differ (``hyperbolic_fluxes/allregime.py``). ``D`` is the Darcy-Forchheimer drag of the porous
medium, with the Kozeny-Carman permeability (``relaxations/darcy.py``, solved exactly after the time
step, or ``sources/darcy.py``, at each stage as in canoP 2.x)::

    k(eps) = eps^3 / ((1 - eps)^2 rp_2C)                 (infinite for eps = 1: no drag)
    D      = -eps^2 mu V / k - eps^3 m C_F |V| V / sqrt(k),   C_F = 1.75 eps / sqrt(150 eps^5)

The equation of state is a stiffened gas with covolume and reference energy (Noble-Abel stiffened
gas, ``model.py``), as for the model onephase; with ``eps = 1`` everywhere the model is the onephase
model.

Variables, in the order of the arrays of canoP (names of the outputs and checkpoints, the vectors
with the components ``_x``, ``_y``, ``_z``), d being the dimension::

    conservative  0 em, 1 emE, 2..1+d emV, 2+d eps     (em = eps m, emE = eps m E, emV = eps m V)
    primitive     0 m, 1 P, 2 T, 3..2+d V, 3+d eps

Parameters (section ``[param]``):

- ``eosFluid.gamma``, ``eosFluid.q``, ``eosFluid.b``, ``eosFluid.pinf``, ``eosFluid.Cv``: equation
  of state (adiabatic index, reference energy, covolume, stiffening pressure, heat capacity at
  constant volume);
- ``eosFluid.mu``, ``eosFluid.eta``: dynamic viscosity and second viscosity coefficient
  (``diffusion_fluxes/viscosity.py``; ``mu`` also in the Darcy drag);
- ``eosFluid.kappa``: thermal conductivity (``diffusion_fluxes/conductivity.py``);
- ``eosFluid.rp_2C``: coefficient of the Kozeny-Carman permeability, ``rp_2C = C / rp^2`` for the
  pore radius rp and the Kozeny constant C (0: infinite permeability, no drag);
- ``gravity_x``, ``gravity_y``, ``gravity_z``: gravity (``sources/gravity.py``, ``sources/darcy.py``);
- ``K``: coefficient of the acoustic impedance of the all-regime flux
  (``hyperbolic_fluxes/allregime.py``);
- ``lowmach_correction_enabled``: 1: low Mach correction of the all-regime flux;
- ``lowmach_correction_scheme``: the low Mach correction with the Darcy correction: 1 all-regime,
  2 entropy satisfying (Chalons et al. 2014), 3 semi-discrete acoustic entropy satisfying;
- ``darcy_correction_enabled``: 1: Darcy-Forchheimer drag in the interface velocity of the
  all-regime flux;
- ``eosFluid.qp``: read but not used.

Port of the model PorousFluid of canoP 2.x (branch 38-correct-diffusion-flux-discretization-SEL).

The option files of the model are in the directories ``initial_conditions``,
``boundary_conditions``, ``refine_conditions``, ``hyperbolic_fluxes``, ``diffusion_fluxes``,
``sources`` and ``relaxations``, one file per value of the option of the input file. They import
``model.py`` and may call its functions and their own.
"""
from physics.common import AXES, get_int, get_real


def variables(dim):
    """Return the variables of the model.

    ``conservative`` and ``primitive``: the variables in the order of the arrays of canoP, also the
    names of the outputs and checkpoints; ``derived``: the derived output fields (``derived_field``
    of ``model.py``); ``nonconservative``: whether the left and right fluxes of a face differ
    (non-conservative products).
    """
    axes = AXES[:dim]
    return {"conservative": ["em", "emE"] + ["emV_" + a for a in axes] + ["eps"],
            "primitive": ["m", "P", "T"] + ["V_" + a for a in axes] + ["eps"],
            "derived": [],
            "nonconservative": True}


def params(dim):
    """Return the parameters of the model, ``{name: value}``.

    The kernels read them through the class ``ModelParameters`` (``make_params`` of ``model.py``).
    """
    res = {}

    res["eos_gamma"] = get_real("param", "eosFluid.gamma", 1.666)
    res["eos_q"] = get_real("param", "eosFluid.q", 0.0)
    res["eos_b"] = get_real("param", "eosFluid.b", 0.0)
    res["eos_pinf"] = get_real("param", "eosFluid.pinf", 0.0)
    res["eos_Cv"] = get_real("param", "eosFluid.Cv", 1.0)
    res["eos_mu"] = get_real("param", "eosFluid.mu", 0.0)
    res["eos_eta"] = get_real("param", "eosFluid.eta", 0.0)
    res["eos_kappa"] = get_real("param", "eosFluid.kappa", 0.0)
    res["eos_rp_2C"] = get_real("param", "eosFluid.rp_2C", 0.0)
    get_real("param", "eosFluid.qp", 0.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["lowmach"] = get_int("param", "lowmach_correction_enabled", 0)
    res["lowmach_scheme"] = get_int("param", "lowmach_correction_scheme", 1)
    res["darcy_correction"] = get_int("param", "darcy_correction_enabled", 0)
    res["K"] = get_real("param", "K", 1.1)

    return res
