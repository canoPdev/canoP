#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physical properties of canoP that need no reference output.

  physics.py outflow --exe-2d canoP_2d [--workdir DIR]
      a problem along x stays uniform along y with outflow (neuman) faces in y
  physics.py mirror --exe-2d canoP_2d [--workdir DIR]
      a reflective wall is a symmetry plane, viscous fluxes included: the half domain with the
      wall gives the half of the symmetric full domain
  physics.py energy --exe-2d canoP_2d [--workdir DIR]
      the relaxations of the 7-equation model conserve the masses and the total energy in a
      closed domain
  physics.py gru --exe-2d canoP_2d [--workdir DIR]
      the GRU scheme keeps the interface sharp and translates it exactly at a uniform velocity and
      pressure, with AMR

Exit code 77 (CTest SKIP_RETURN_CODE) when numpy or h5py is missing.
"""
import argparse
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
    """viscous blast with walls: the half domain [0, 0.5] x [0, 1] with a wall at x = 0.5 equals
    the half x < 0.5 of the full domain, symmetric about x = 0.5 (onephase, twophase7eq)"""
    ok = True
    viscous = {"amr.periodic_x": 0, "amr.periodic_y": 0, "simulation.time_order": 2, "blast.x_c": 0.5, "blast.y_c": 0.4,
               "physics.diffusion_flux": "viscosity"}
    models = [
        ("settings_onephase_blast", dict(viscous, **{"param.eosFluid.mu": 0.02, "param.eosFluid.eta": 0.01}),
         ["m", "mE", "mV_x", "mV_y"]),
        ("settings_twophase7eq_blast", dict(viscous, **TWO_PHASE, **RELAXATIONS, **{
            "param.eos_g.mu": 0.02, "param.eos_l.mu": 0.03, "param.eos_g.eta": 0.01}),
         ["mg", "ml", "ag", "mgEg", "mlEl", "mgVg_x", "mgVg_y", "mlVl_x", "mlVl_y"]),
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


def outputs(final):
    """the outputs of a run, in the order of the time steps"""
    d = os.path.dirname(final)
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".h5") and "_iter" in f]


def cell_sizes(path):
    """the sizes of the cells of an output"""
    with h5py.File(path, "r") as f:
        xyz = f["unstructured_mesh/coordinates"][()][f["unstructured_mesh/connectivity"][()]]
    return xyz[:, :, 0].max(axis=1) - xyz[:, :, 0].min(axis=1)


def gru(args):
    """GRU scheme (twophase5eq): sharp colour and exact translation of a square at uniform velocity and
    pressure, with AMR"""
    ok = True
    names = ["ag", "mg", "ml", "m", "P", "V_x", "V_y"]

    # square of gas in liquid at V = (0.5, 0.25), P = 10, periodic, AMR
    case = Case("gru_square", "settings_twophase5eq_gru_square", (4, 6), 0.5, {"io.save_count": 10}, reference=None)
    final = reg.run_canop(case, args.exe_2d, os.path.join(args.workdir, case.name))
    print(case.name + ": square transported at a uniform velocity and pressure, AMR")
    area0 = centroid0 = None
    worst = {"colour": 0.0, "P": 0.0, "V": 0.0, "area": 0.0, "centroid": 0.0}
    for path in outputs(final):
        keys, d = read(path, names)
        h = cell_sizes(path)
        with h5py.File(path, "r") as f:
            t = f["run"].attrs["time"]
        vol = h * h
        x = keys / 2.0**20
        area = np.sum(d["ag"] * vol)
        centroid = np.sum((d["ag"] * vol)[:, None] * x, axis=0) / area
        if area0 is None:
            area0, centroid0 = area, centroid
        exact = (centroid0 + np.array([0.5, 0.25]) * t) % 1.0
        worst["colour"] = max(worst["colour"], np.abs(d["ag"] - np.round(d["ag"])).max())
        worst["P"] = max(worst["P"], np.abs(d["P"] - 10.0).max() / 10.0)
        worst["V"] = max(worst["V"], np.abs(d["V_x"] - 0.5).max(), np.abs(d["V_y"] - 0.25).max())
        worst["area"] = max(worst["area"], abs(area - area0) / area0)
        worst["centroid"] = max(worst["centroid"], np.abs(centroid - exact).max() / h.min())
    ok = check("max |ag - round(ag)|", worst["colour"], 0.0) and ok
    ok = check("max |P - P0| / P0", worst["P"], 1e-13) and ok
    ok = check("max |V - V0| / |V0|", worst["V"] / 0.5, 1e-13) and ok
    ok = check("relative change of the area of the gas", worst["area"], 1e-14) and ok
    # the interface moves by whole cells (random choice): within about one cell of the exact position
    ok = check("distance of the centroid to the exact one / smallest cell", worst["centroid"], 1.5) and ok
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["outflow", "mirror", "energy", "gru"])
    p.add_argument("--exe-2d", required=True)
    p.add_argument("--workdir", default=os.path.join(os.getcwd(), "physics_runs"))
    args = p.parse_args()
    args.exe_2d = os.path.abspath(args.exe_2d)
    try:
        ok = {"outflow": outflow, "mirror": mirror, "energy": energy, "gru": gru}[args.check](args)
    except RuntimeError as e:
        print(e)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
