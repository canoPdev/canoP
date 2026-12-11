#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Regression tests of canoP: short runs compared cell by cell with stored reference outputs.

  regression.py list [--dim 2|3]
      names of the cases (see cases.py)
  regression.py run CASE --exe-2d canoP_2d --exe-3d canoP_3d [--workdir DIR]
      run canoP on the case and compare its final output with references/CASE.h5
  regression.py reference [CASE ...] [--legacy-root DIR] [--legacy-ld-path DIR]
                          [--exe-2d canoP_2d --exe-3d canoP_3d] [--canop-version VERSION]
                          [--workdir DIR]
      produce the reference outputs of the given cases (all by default): for the cases with
      reference = "legacy", with the code that produced them (see cases.py), installed in DIR
      (its settings/ and build/src/canoP_<dim>d; --legacy-ld-path is prepended to its
      LD_LIBRARY_PATH); for the cases with reference = "canop", with the given canoP executables
      (provenance "canoP VERSION")

The comparison checks the number of time steps, the mesh (cell centres) and every conservative
variable: max|new - ref| / max|ref| <= tol (case.tol, 1e-8 by default; the scale of a component of
a vector or of a tensor is the maximum of all its components). The pressures and the other derived variables are
not compared: with stiffened gases (pinf ~ 1e9) they amplify the round-off errors of the
conservative variables.

Exit code 77 (CTest SKIP_RETURN_CODE) when numpy or h5py is missing.
"""
import argparse
import configparser
import glob
import os
import re
import shutil
import subprocess
import sys

try:
    import h5py
    import numpy as np
except ImportError:  # pragma: no cover
    print("regression tests need numpy and h5py")
    sys.exit(77)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cases import CASES, CASES_BY_NAME, CONSERVATIVE, SYM_TENSORS, VECTORS  # noqa: E402

SOURCE_DIR = os.path.dirname(os.path.dirname(HERE))
SETTINGS_DIR = os.path.join(SOURCE_DIR, "settings")
REFERENCE_DIR = os.path.join(HERE, "references")
AXES = "xyz"


# =============================================================================
# settings
# =============================================================================
def split_key(key):
    """'param.eos_g.gamma' -> ('param', 'eos_g.gamma')"""
    section, _, name = key.partition(".")
    return section, name


def read_ini(path):
    """ini file, keys case sensitive, inline comments after ; or #"""
    cp = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), interpolation=None)
    cp.optionxform = str
    cp.read(path)
    return cp


def model_of(case):
    """simulation.model of the base settings file of a case"""
    return read_ini(os.path.join(SETTINGS_DIR, case.base + ".ini")).get("simulation", "model")


def case_settings(case):
    """all the overrides of a case, including the mesh, time and output ones"""
    s = {
        "amr.min_refine": case.levels[0],
        "amr.max_refine": case.levels[1],
        "simulation.tmax": case.tmax,
        "io.save_count": 1,
        "io.output_prefix": case.name,
    }
    s.update(case.overrides)
    return s


def format_value(value):
    """value as written in the ini file (booleans as 0 or 1)"""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_ini(case, path):
    """input file of a case: its base settings file with the overrides of case_settings()"""
    cp = read_ini(os.path.join(SETTINGS_DIR, case.base + ".ini"))
    for key, value in case_settings(case).items():
        section, name = split_key(key)
        if not cp.has_section(section):
            cp.add_section(section)
        cp.set(section, name, format_value(value))
    with open(path, "w", encoding="utf-8") as f:
        cp.write(f)


def lua_value(value):
    """value as a Lua literal (booleans as 0 or 1)"""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, str):
        return '"%s"' % value
    return repr(value)


# model names of the "legacy" reference code, used in the names of its settings files
LEGACY_MODELS = {"onephase": "monofluid", "twophase5eq": "bifluid5eq", "twophase7eq": "bifluid7eq"}


def legacy_base(base):
    """name of the Lua settings file of the "legacy" reference code for a base settings file"""
    return re.sub(r"(?<=_)(%s)(?=_)" % "|".join(LEGACY_MODELS), lambda m: LEGACY_MODELS[m.group(1)], base)


# relaxations that are several options of the "legacy" reference code
LEGACY_RELAXATIONS = {"pressure_velocity_relaxation": ("pressure_relaxation", "velocity_relaxation")}


def legacy_settings(settings):
    """the overrides as options of the "legacy" reference code: section callback, values
    <name>_enabled (hydrodynamics_flux, <name>_flux of the diffusion, <name>_term of the sources
    and relaxations)"""
    res = {}
    for key, value in settings.items():
        section, name = split_key(key)
        if key == "simulation.scalar_limiter":
            res["callback.scalar_limiter"] = value
        elif section != "physics":
            res[key] = value
        elif name in ("initial_condition", "boundary_condition", "refine_condition"):
            res["callback." + name] = value
        elif name == "hyperbolic_flux":
            res["callback.hydrodynamics_flux"] = value if value == "none" else value + "_enabled"
        elif value == "none":
            continue
        elif name == "diffusion_flux":
            res["callback.%s_flux" % value] = value + "_enabled"
        elif name == "source":
            res["callback.%s_term" % value] = value + "_enabled"
        elif name == "relaxation":
            for r in LEGACY_RELAXATIONS.get(value, (value,)):
                res["callback.%s_term" % r] = r + "_enabled"
        else:
            raise ValueError("%s: no option of canoP 2.x" % key)
    return res


def write_lua(case, legacy_settings_dir, path):
    """Lua input file of the "legacy" reference code: the Lua file of the base case, then the
    overrides as Lua statements"""
    with open(os.path.join(legacy_settings_dir, legacy_base(case.base) + ".lua"), encoding="utf-8") as f:
        lua = f.read()
    lines = ["", "-- regression test overrides"]
    defined = set()
    settings = legacy_settings(case_settings(case))
    settings["io.write_variables"] = ", ".join(CONSERVATIVE[model_of(case)])
    for key, value in settings.items():
        parts = key.split(".")
        for i in range(1, len(parts)):
            table = ".".join(parts[:i])
            if table not in defined:
                lines.append("%s = %s or {}" % (table, table))
                defined.add(table)
        lines.append("%s = %s" % (key, lua_value(value)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(lua + "\n".join(lines) + "\n")


# =============================================================================
# outputs
# =============================================================================
def centres(conn, coords, dim):
    """cell centres from the connectivity and the vertices, in units of the length of the domain
    along x"""
    c = coords[conn].mean(axis=1)[:, :dim].astype(np.float64)
    # normalized: the "legacy" reference outputs have coordinates in tree units (without amr.ltree)
    lo = coords[:, :dim].min(axis=0)
    length = coords[:, 0].max() - coords[:, 0].min()
    return (c - lo) / length


def sort_cells(c):
    """cell order by centre (exact for the dyadic centres of the AMR meshes)"""
    keys = np.round(c * 2**24).astype(np.int64)
    return np.lexsort(tuple(keys[:, d] for d in range(c.shape[1])))


def expand(names, dim):
    """names with the vectors and the symmetric tensors replaced by their components (mV -> mV_x,
    mV_y; M2 -> M2_xx, M2_xy, M2_yy: the lower triangle, row by row, as in the outputs)"""
    out = []
    for n in names:
        if n in VECTORS:
            out += ["%s_%s" % (n, AXES[d]) for d in range(dim)]
        elif n in SYM_TENSORS:
            out += ["%s_%s%s" % (n, AXES[j], AXES[i]) for i in range(dim) for j in range(i + 1)]
        else:
            out.append(n)
    return out


def read_canop(path, names, dim):
    """cell centres, variables (vectors and tensors expanded) and number of time steps of a canoP
    output"""
    with h5py.File(path, "r") as f:
        c = centres(f["unstructured_mesh/connectivity"][()], f["unstructured_mesh/coordinates"][()], dim)
        data = {n: f["celldata/" + n][()] for n in expand(names, dim)}
        nsteps = int(f["run"].attrs["iteration"])
    return c, data, nsteps


def read_legacy(path, names, dim):
    """cell centres and variables (vectors expanded) of an output of the "legacy" reference code"""
    with h5py.File(path, "r") as f:
        c = centres(f["connectivity"][()], f["coordinates"][()], dim)
        data = {}
        for n in names:
            v = f[n][()]
            if v.ndim == 1:
                data[n] = v
            else:
                for d in range(dim):
                    data["%s_%s" % (n, AXES[d])] = v[:, d]
    return c, data


def write_reference(path, c, data, nsteps, provenance):
    """reference output: centres and variables sorted by centre, number of time steps, provenance"""
    order = sort_cells(c)
    with h5py.File(path, "w") as f:
        f.attrs["provenance"] = provenance
        f.attrs["nsteps"] = nsteps
        f.create_dataset("centres", data=c[order], compression="gzip")
        for n, v in data.items():
            f.create_dataset("data/" + n, data=np.asarray(v, dtype=np.float64)[order], compression="gzip")


def compare(case, output, reference):
    """returns the list of failures (empty if the output matches the reference)"""
    model = model_of(case)
    c, data, nsteps = read_canop(output, CONSERVATIVE[model], case.dim)
    order = sort_cells(c)
    failures = []
    with h5py.File(reference, "r") as f:
        ref_steps = int(f.attrs["nsteps"])
        print("reference: %s, %d steps" % (f.attrs["provenance"], ref_steps))
        if nsteps != ref_steps:
            failures.append("number of time steps: %d (reference %d)" % (nsteps, ref_steps))
        rc = f["centres"][()]
        if rc.shape != c.shape or np.abs(rc - c[order]).max() > 1e-9:
            failures.append("meshes differ: %d cells (reference %d)" % (c.shape[0], rc.shape[0]))
            return failures
        names = sorted(f["data"])
        for n in names:
            ref = f["data/" + n][()]
            new = data[n][order]
            # components of a vector or a tensor: scale of all its components
            group = [m for m in names if re.sub("_[xyz]+$", "", m) == re.sub("_[xyz]+$", "", n)]
            scale = max(max(np.abs(f["data/" + m][()]).max() for m in group), 1e-300)
            err = np.abs(new - ref).max() / scale
            status = "ok" if err <= case.tol else "FAILED"
            print("  %-8s max|ref| = %.4e   Linf rel = %.3e   %s" % (n, scale, err, status))
            if not err <= case.tol:
                failures.append("%s: Linf rel = %.3e > %.1e" % (n, err, case.tol))
    return failures


def final_output(workdir, prefix, legacy):
    """last output file of a run of canoP, or of the "legacy" reference code"""
    pattern = prefix + ("_[0-9][0-9][0-9][0-9][0-9].h5" if legacy else "_iter*.h5")
    files = sorted(glob.glob(os.path.join(workdir, pattern)))
    if not files:
        raise RuntimeError("no output %s in %s" % (pattern, workdir))
    return files[-1]


# =============================================================================
# runs
# =============================================================================
def run(cmd, workdir, env=None, log="run.log"):
    """run cmd in workdir with its output in log; RuntimeError with the end of the log on failure"""
    with open(os.path.join(workdir, log), "w", encoding="utf-8") as out:
        res = subprocess.run(cmd, cwd=workdir, stdout=out, stderr=subprocess.STDOUT, env=env, check=False)
    if res.returncode != 0:
        with open(os.path.join(workdir, log), encoding="utf-8") as f:
            tail = f.readlines()[-20:]
        raise RuntimeError("%s failed (exit code %d):\n%s" % (" ".join(cmd), res.returncode, "".join(tail)))


def run_canop(case, exe, workdir):
    """run canoP on a case in a new workdir, return its final output"""
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    write_ini(case, os.path.join(workdir, "case.ini"))
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OMP_PROC_BIND", "false")
    run([os.path.abspath(exe), "case.ini"], workdir, env)
    return final_output(workdir, case.name, legacy=False)


def run_legacy(case, legacy_root, ld_path, workdir):
    """run the "legacy" reference code on a case in a new workdir: final output, number of steps"""
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    write_lua(case, os.path.join(legacy_root, "settings"), os.path.join(workdir, "case.lua"))
    env = dict(os.environ)
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    exe = os.path.join(legacy_root, "build", "src", "canoP_%dd" % case.dim)
    run([exe, "case.lua"], workdir, env)
    with open(os.path.join(workdir, "run.log"), encoding="utf-8") as f:
        nsteps = sum(1 for line in f if re.match(r"^\[p4est\] \[\d+\] t =", line))
    return final_output(workdir, case.name, legacy=True), nsteps


def exe_for(case, args):
    """canoP executable of the dimension of a case"""
    exe = args.exe_2d if case.dim == 2 else args.exe_3d
    if not exe:
        raise RuntimeError("missing --exe-%dd" % case.dim)
    return exe


def cmd_list(args):
    """regression.py list"""
    for c in CASES:
        if args.dim is None or c.dim == args.dim:
            print(c.name)
    return 0


def cmd_run(args):
    """regression.py run: 0 if the output matches the reference output"""
    case = CASES_BY_NAME[args.case]
    workdir = os.path.join(args.workdir, case.name)
    reference = os.path.join(REFERENCE_DIR, case.name + ".h5")
    try:
        output = run_canop(case, exe_for(case, args), workdir)
    except RuntimeError as e:
        print(e)
        return 1
    if not os.path.exists(reference):
        print("missing reference %s" % reference)
        return 1
    failures = compare(case, output, reference)
    for f in failures:
        print("FAILED: " + f)
    return 1 if failures else 0


def cmd_reference(args):
    """regression.py reference: write references/<case>.h5"""
    status = 0
    for name in args.cases or [c.name for c in CASES]:
        case = CASES_BY_NAME[name]
        workdir = os.path.join(args.workdir, case.name)
        names = CONSERVATIVE[model_of(case)]
        try:
            if case.reference == "legacy":
                if not args.legacy_root:
                    print("%s: skipped (needs --legacy-root)" % name)
                    continue
                output, nsteps = run_legacy(case, args.legacy_root, args.legacy_ld_path, workdir + "_legacy")
                c, data = read_legacy(output, names, case.dim)
                provenance = "canoP-legacy"
            else:
                if not (args.exe_2d or args.exe_3d):
                    print("%s: skipped (needs --exe-2d/--exe-3d)" % name)
                    continue
                output = run_canop(case, exe_for(case, args), workdir + "_canop")
                c, data, nsteps = read_canop(output, names, case.dim)
                provenance = "canoP " + args.canop_version
        except RuntimeError as e:
            print("%s: %s" % (name, e))
            status = 1
            continue
        write_reference(os.path.join(REFERENCE_DIR, name + ".h5"), c, data, nsteps, provenance)
        print("%s: %d cells, %d steps (%s)" % (name, c.shape[0], nsteps, provenance))
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")
    pl = sub.add_parser("list")
    pl.add_argument("--dim", type=int)
    pr = sub.add_parser("run")
    pr.add_argument("case", choices=sorted(CASES_BY_NAME))
    pf = sub.add_parser("reference")
    pf.add_argument("cases", nargs="*")
    pf.add_argument("--legacy-root")
    pf.add_argument("--legacy-ld-path")
    pf.add_argument("--canop-version", default="")
    for q in (pr, pf):
        q.add_argument("--exe-2d")
        q.add_argument("--exe-3d")
        q.add_argument("--workdir", default=os.path.join(os.getcwd(), "regression_runs"))
    args = p.parse_args()
    if args.command == "list":
        return cmd_list(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "reference":
        return cmd_reference(args)
    p.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
