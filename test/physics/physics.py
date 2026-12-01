#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physical properties of canoP that need no reference output.

  physics.py outflow --exe-2d canoP_2d [--workdir DIR]
      a problem along x stays uniform along y with outflow (neuman) faces in y
  physics.py mirror --exe-2d canoP_2d [--workdir DIR]
      a reflective wall is a symmetry plane, viscous fluxes and kinetic fluxes of particles
      included: the half domain with the wall gives the half of the symmetric full domain
  physics.py energy --exe-2d canoP_2d [--workdir DIR]
      the relaxations of the 7-equation model conserve the masses and the total energy in a
      closed domain
  physics.py drag --exe-2d canoP_2d [--workdir DIR]
      the drag and the gravity of the particles (particleflow) are exact over a time step: a
      uniform velocity follows the exact solution of dV/dt = (Uf - V) / tau + g

Exit code 77 (CTest SKIP_RETURN_CODE) when numpy or h5py is missing.
"""
import argparse
import math
import os
import sys

try:
    import h5py
    import numpy as np
except ImportError:  # pragma: no cover
    print("physics tests need numpy and h5py")
    sys.exit(77)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "regression"))
import regression as reg  # noqa: E402
from cases import RELAXATIONS, SHOCK_TUBE_5EQ, SHOCK_TUBE_7EQ, TWO_PHASE, WALLS, Case  # noqa: E402


def read(path, names):
    """cell centres (x, y as integers, in units of 2^-20) and the given variables of an output"""
    with h5py.File(path, "r") as f:
        xyz = f["unstructured_mesh/coordinates"][()][f["unstructured_mesh/connectivity"][()]].mean(axis=1)
        data = {n: f["celldata/" + n][()] for n in names}
    return np.round(xyz[:, :2] * 2**20).astype(np.int64), data


def check(name, value, tol):
    """print a checked quantity; true if value <= tol"""
    ok = value <= tol
    print("  %-50s %.3e  %s" % (name, value, "ok" if ok else "FAILED (> %.1e)" % tol))
    return ok


def outflow(args):
    """Riemann problems along x with outflow faces in y (every model): no variation along y"""
    ok = True
    cases = [
        (Case("outflow_onephase", "settings_onephase_rarefaction", 5, 0.05, reference=None),
         ["m", "mE", "mV_x", "mV_y"]),
        (Case("outflow_twophase5eq", "settings_twophase5eq_rarefaction", 5, 0.1,
              dict(SHOCK_TUBE_5EQ, **{"amr.periodic_y": 0}), reference=None),
         ["mg", "ml", "ag", "mE", "mV_x", "mV_y"]),
        (Case("outflow_twophase7eq", "settings_twophase7eq_rarefaction", 5, 0.1,
              dict(SHOCK_TUBE_7EQ, **{"amr.periodic_y": 0}), reference=None),
         ["mg", "ml", "ag", "mgEg", "mgVg_x", "mgVg_y", "mlVl_y"]),
        # two slabs of particles crossing along x (two-node states), dragged by a carrier flow
        # towards (1, 1): they leave through the face ymax
        (Case("outflow_particleflow", "settings_particleflow_focusing_ring", 5, 0.5,
              {"amr.ntree_x": 1, "amr.ntree_y": 1, "physics.initial_condition": "jet_crossing_1d",
               "physics.relaxation": "drag", "param.tau": 0.5, "param.cfl_velocity": 1.0}, reference=None),
         ["M0", "M1_x", "M1_y", "M2_xx", "M2_xy", "M2_yy", "M3_x", "M3_y"]),
    ]
    for case, names in cases:
        keys, data = read(reg.run_canop(case, args.exe_2d, os.path.join(args.workdir, case.name)), names)
        print(case.name)
        for n in names:
            v = data[n]
            var = max(np.ptp(v[keys[:, 0] == x]) for x in np.unique(keys[:, 0]))
            ok = check("%s: max variation along y / max" % n, var / max(np.abs(v).max(), 1e-300), 1e-14) and ok
    return ok


def mirror(args):
    """viscous blast with walls (onephase, twophase7eq), ring of particles focusing on a point of the
    symmetry plane, with walls, the drag, the BGK relaxation and the gravity (particleflow): the half
    domain [0, 0.5] x [0, 1] with a wall at x = 0.5 equals the half x < 0.5 of the full domain,
    symmetric about x = 0.5"""
    ok = True
    viscous = {"amr.periodic_x": 0, "amr.periodic_y": 0, "simulation.time_order": 2, "blast.x_c": 0.5, "blast.y_c": 0.4,
               "physics.diffusion_flux": "viscosity"}
    # the particles of the ring cross at its centre, on the wall of the half domain, from t ~ 0.02
    ring = {"amr.ntree_x": 1, "amr.ntree_y": 1, "physics.boundary_condition": "reflective",
            "focusing_ring.x_c": 0.5, "focusing_ring.y_c": 0.45, "focusing_ring.radius": 0.15,
            "focusing_ring.thickness": 0.15, "physics.relaxation": "drag_bgk", "param.tau": 0.5, "param.tau_BGK": 0.2,
            "param.gravity_y": -1.0}
    models = [
        ("settings_onephase_blast", dict(viscous, **{"param.eosFluid.mu": 0.02, "param.eosFluid.eta": 0.01}),
         ["m", "mE", "mV_x", "mV_y"]),
        ("settings_twophase7eq_blast", dict(viscous, **TWO_PHASE, **RELAXATIONS, **{
            "param.eos_g.mu": 0.02, "param.eos_l.mu": 0.03, "param.eos_g.eta": 0.01}),
         ["mg", "ml", "ag", "mgEg", "mlEl", "mgVg_x", "mgVg_y", "mlVl_x", "mlVl_y"]),
        ("settings_particleflow_focusing_ring", ring,
         ["M0", "M1_x", "M1_y", "M2_xx", "M2_xy", "M2_yy", "M3_x", "M3_y"]),
    ]
    for base, over, names in models:
        full = Case(base + "_full", base, 5, 0.08, over, reference=None)
        half = Case(base + "_half", base, 4, 0.08, dict(over, **{"amr.ntree_y": 2, "amr.ltree": 0.5}), reference=None)
        kf, df = read(reg.run_canop(full, args.exe_2d, os.path.join(args.workdir, full.name)), names)
        kh, dh = read(reg.run_canop(half, args.exe_2d, os.path.join(args.workdir, half.name)), names)
        sel = kf[:, 0] < 2**19  # x < 0.5
        of = np.lexsort((kf[sel, 0], kf[sel, 1]))
        oh = np.lexsort((kh[:, 0], kh[:, 1]))
        print(base + ": half domain with a wall at x = 0.5 / full domain")
        if not (kf[sel][of] == kh[oh]).all():
            print("  meshes differ")
            return False
        for n in names:
            a, b = df[n][sel][of], dh[n][oh]
            ok = check("%s: max |half - full| / max" % n, np.abs(a - b).max() / max(np.abs(a).max(), 1e-300),
                       1e-12) and ok
    return ok


def energy(args):
    """two-phase blast with walls and the relaxations of the 7-equation model: the integrals of
    the masses and of the total energy are conserved"""
    case = Case("energy_twophase7eq", "settings_twophase7eq_blast", 5, 0.12, dict(TWO_PHASE, **WALLS, **RELAXATIONS),
                reference=None)
    out = reg.run_canop(case, args.exe_2d, os.path.join(args.workdir, case.name))
    names = ["mg", "ml", "mgEg", "mlEl"]
    first = sorted(f for f in os.listdir(os.path.dirname(out)) if f.endswith(".h5") and "_iter" in f)[0]
    _, d0 = read(os.path.join(os.path.dirname(out), first), names)
    _, d1 = read(out, names)
    print(case.name + ": closed domain, pressure and velocity relaxations")
    ok = True
    for n in ["mg", "ml"]:
        ok = check("relative change of the integral of %s" % n, abs(d1[n].sum() - d0[n].sum()) / d0[n].sum(),
                   1e-13) and ok
    E0, E1 = (d0["mgEg"] + d0["mlEl"]).sum(), (d1["mgEg"] + d1["mlEl"]).sum()
    return check("relative change of the total energy", abs(E1 - E0) / E0, 1e-13) and ok


def drag(args):
    """bump of particles with a uniform velocity V0, no carrier flow (Uf = 0), periodic (particleflow,
    time_order = 2): the drag and the gravity are applied once after each time step, exactly, so the
    velocity M1 / M0 stays uniform and is, at the final time t, V0 exp(-t / tau) + g tau (1 - exp(-t / tau))
    with the drag (relaxations drag and drag_bgk), V0 + g t with the gravity alone; the mass is
    conserved"""
    tau, g, v0 = 0.05, (0.3, -1.0), (1.1, 1.2)
    bump = {"physics.initial_condition": "bump", "bump.radius": 0.3, "bump.v_x": v0[0], "bump.v_y": v0[1],
            "param.tau": tau, "param.gravity_x": g[0], "param.gravity_y": g[1]}
    names = ["M0", "M1_x", "M1_y"]
    ok = True
    for relaxation in ("drag", "drag_bgk", "gravity"):
        case = Case("drag_particleflow_" + relaxation, "settings_particleflow_taylor_green", 5, 0.2,
                    dict(bump, **{"physics.relaxation": relaxation}), reference=None)
        out = reg.run_canop(case, args.exe_2d, os.path.join(args.workdir, case.name))
        first = sorted(f for f in os.listdir(os.path.dirname(out)) if f.endswith(".h5") and "_iter" in f)[0]
        _, d0 = read(os.path.join(os.path.dirname(out), first), names)
        _, d1 = read(out, names)
        with h5py.File(out, "r") as f:
            t, nsteps = float(f["run"].attrs["time"]), int(f["run"].attrs["iteration"])
        if relaxation == "gravity":
            exact = [v0[d] + g[d] * t for d in range(2)]
        else:
            e = math.exp(-t / tau)
            exact = [v0[d] * e + g[d] * tau * (1.0 - e) for d in range(2)]
        print("%s: uniform velocity, t = %g, %d steps, mean dt / tau = %.2f" % (case.name, t, nsteps,
                                                                                t / nsteps / tau))
        err = max(np.abs(d1["M1_" + a] / d1["M0"] - exact[d]).max() for d, a in enumerate("xy"))
        ok = check("max |M1 / M0 - exact velocity| / |V0|", err / math.hypot(*v0), 1e-12) and ok
        ok = check("relative change of the integral of M0", abs(d1["M0"].sum() - d0["M0"].sum()) / d0["M0"].sum(),
                   1e-13) and ok
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["outflow", "mirror", "energy", "drag"])
    p.add_argument("--exe-2d", required=True)
    p.add_argument("--workdir", default=os.path.join(os.getcwd(), "physics_runs"))
    args = p.parse_args()
    args.exe_2d = os.path.abspath(args.exe_2d)
    try:
        ok = {"outflow": outflow, "mirror": mirror, "energy": energy, "drag": drag}[args.check](args)
    except RuntimeError as e:
        print(e)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
