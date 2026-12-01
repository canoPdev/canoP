# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""MCP server of canoP studio, for AI agents.

The tools (parameters, build, run, logs, campaigns, view, statistics, images of the view) are
served over MCP (streamable HTTP, bearer token), so that an agent such as Claude Code drives the
running studio while the browser shows every change live. The MCP bridge (canop_mcp_bridge.py)
imports this module alone, without trame, for TOOLS and SYSTEM_PROMPT.

install(app, port) is called by canop_app.main() with the application module.
"""

import asyncio
import base64
import contextlib
import io
import json
import os
import secrets
import sys
import time

import numpy as np

# tools/ holds canop_core (standard library only): canop_app puts it in sys.path, but the MCP bridge
# (canop_mcp_bridge.py) imports this module alone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import canop_core  # noqa: E402

app = None  # the canop_app module, set by install()

# matplotlib names of the vtk.js presets of the view
MPL_CMAPS = {
    "Cool to Warm": "coolwarm",
    "Viridis (matplotlib)": "viridis",
    "Inferno (matplotlib)": "inferno",
    "Plasma (matplotlib)": "plasma",
    "Jet": "jet",
    "Rainbow Desaturated": "rainbow",
    "Black-Body Radiation": "hot",
    "Grayscale": "gray",
}

# settings an agent may change; the fields run by the shell (environment
# setup, cmake options, extra arguments, slurm lines) stay with the user
AGENT_SETTINGS = {
    "dim": "integer",
    "build_dir": "string",
    "run_dir": "string",
    "launcher": "string",
    "nprocs": "integer",
    "omp_threads": "integer",
    "build_jobs": "integer",
    "build_launcher": "string",
    "kokkos_backend": "string",
    "kokkos_arch_host": "string",
    "kokkos_arch_gpu": "string",
    "gpus_per_task": "integer",
}

PHYSICS_MODELS = canop_core.physics_models(canop_core.DEFAULT_SOURCE_DIR)

SYSTEM_PROMPT = """You assist a computational physicist who uses canoP studio, a web application
around canoP, an AMR finite volume code (p4est octrees, Kokkos) whose physics is written in Python
with pykokkos: one directory per model in physics/ (%s), chosen in the ini by simulation.model.
There is one executable per dimension, canoP_2d and canoP_3d (setting dim). The options of the
ini (physics.initial_condition, physics.boundary_condition, physics.hyperbolic_flux, ...)
name files of physics/<model>/<category>/; get_parameters gives their valid values (choices) and
the parameters the physics reads (with their defaults). Each campaign (hors-campagne included) has
its own copy of the physics, _campaigns/<campaign>/physics/, in the git repository of the campaign:
the runs use it, not physics/ of the sources; each launch commits it, copies its commit in the run
(canoP_physics/) and writes the commits of canoP and of the physics at the top of the ini (lines
'# [canoP studio]'). The first run of a model after a change of
its physics files compiles its kernels with pykokkos (about 10 s per kernel, a line 'pykokkos: ...
compiled' each in the log, about 1 min more the first time for a compiler and Kokkos; kept in
<build>/pykokkos_cache): do not take it for a hang. canoP runs on the host (kokkos_backend
OpenMP) or on a GPU (Cuda for NVIDIA, HIP for AMD, with kokkos_arch_gpu the architecture of the
GPU, e.g. AMPERE80 for an A100, AMD_GFX90A for an MI250X; its kernels are compiled by the first run
on a GPU node, 20 to 45 s each, not on a login node). Each backend has its own environment, CMake
options, Slurm lines of the runs (user only) and GPU architecture, switched with kokkos_backend.
The build of canoP also builds its shared Kokkos (at the first configuration, a few minutes)
and pykokkos-base; build_launcher 'sbatch' compiles on a compute node (a Slurm job, build_jobs
cores, Cuda and HIP included: no GPU needed) instead of the login node ('direct'). Through the
tools you can read and edit the ini parameter file shown in the editor, build the code,
run it, read the logs, and look at the results shown in the view
(fields, time steps, 3D slices, images, statistics, line profiles).

Every change you make appears live in the user's browser. Keep runs small when the launcher is
'direct' (a shared login node): low AMR levels, few steps; suggest sbatch for real runs. The
shell settings (modules, cmake options, slurm lines) are only editable by the user. Answer in the
language of the user, concisely; report numbers from the tools, not guesses.

For parameter studies, use campaigns (create_campaign, submit_campaign, campaign_status, show_run):
each run keeps its ini, log, outputs, view and metrics. Submitting uses cluster time: before
submit_campaign, tell the user how many runs with which parameters; more than a few tens of runs
needs their explicit go-ahead.

Dynamic campaigns (e.g. refine until an error target): loop add_runs, submit_campaign,
wait_campaign, and decide from the metrics. Before each new step, estimate its cost from the
elapsed_s of the runs done (about x8 per AMR level in 2D, x16 in 3D) and compare it with the Slurm
time limit (slurm_options); stop and ask the user when a run would exceed it or take more than
about 30 minutes, when the target cannot be reached within the limits they gave (levels, runs,
time), or when the observed convergence is erratic. Report each step: values, observed order,
error estimate, decision.""" % ", ".join(PHYSICS_MODELS)


class ToolError(Exception):
    """Error reported to the model as a tool error."""


def _state():
    """The trame state of the studio."""
    return app.state


def _settings_dict():
    """Settings as a dict, with the resolved build and run directories and the run shown."""
    s = app.current_settings()
    d = s.to_dict()
    d["build_dir_resolved"] = s.build
    d["run_dir_resolved"] = s.run_directory(app.run_name())
    d["run_shown_in_view"] = app.viewed_run_dir()
    return d


def _arg(args, name, kind, default=None, required=False):
    """Argument `name` of a tool call, checked against `kind` (string, integer, number or boolean).

    Return `default` when it is absent; raise ToolError when it is required and absent, or of
    another type.
    """
    value = args.get(name, default)
    if value is None:
        if required:
            raise ToolError("missing argument %r" % name)
        return default
    if kind == "string" and not isinstance(value, str):
        raise ToolError("%r must be a string" % name)
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ToolError("%r must be an integer" % name)
        value = int(value)
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError("%r must be a number" % name)
        value = float(value)
    if kind == "boolean" and not isinstance(value, bool):
        raise ToolError("%r must be a boolean" % name)
    return value


def _require_data():
    """Raise ToolError when no results are loaded."""
    if not _state().has_data:
        raise ToolError("no results loaded: call open_results() first")


def _time_index(args, default):
    """Time index of `args`, negative from the last time step, checked against the results."""
    i = _arg(args, "time_index", "integer", default)
    n = len(app.results.times)
    if i < 0:
        i += n
    if not 0 <= i < n:
        raise ToolError("time_index out of range (0..%d)" % (n - 1))
    return i


# --------------------------------------------------------------------------
# tool implementations: t_<name> implements the tool <name> of TOOLS and
# returns (JSON data, PNG bytes or None)
# --------------------------------------------------------------------------


def t_get_status(args):
    st = _state()
    times = list(st.time_values or [])
    return {
        "settings": _settings_dict(),
        "executable": app.current_settings().executable(),
        "build_state": st.build_state or "not started",
        "run_state": st.run_state or "not started",
        "ini_path": st.ini_path,
        "ini_unsaved_changes": bool(st.ini_dirty),
        "ini_keys_unknown_to_code": st.ini_unknown,
        "results": {
            "loaded": bool(st.has_data),
            "file": st.data_file,
            "dimension": st.dim,
            "n_cells": st.n_cells,
            "n_times": len(times),
            "times": times if len(times) <= 50 else times[:3] + ["..."] + times[-3:],
            "time_index": st.time_index,
            "fields": st.fields,
        },
        "view": {k: st[k] for k in ("field", "preset", "color_range", "auto_range", "show_edges",
                                    "show_arrows", "arrow_density",
                                    "view_mode", "slice_axis", "slice_pos")},
    }, None


def t_list_examples(args):
    model = _arg(args, "model", "string")
    source = app.current_settings().source
    examples = []
    for path in app.core.example_inis(source, model):
        try:
            with open(os.path.join(source, path), encoding="utf-8", errors="replace") as fd:
                examples.append({"path": path, "model": app.core.ini_model(fd.read())})
        except OSError:
            pass
    return {"model": model or "all", "examples": examples}, None


def t_load_ini(args):
    path = os.path.expanduser(_arg(args, "path", "string", required=True))
    if not os.path.isabs(path):
        path = os.path.join(app.current_settings().source, path)
    if not os.path.isfile(path):
        raise ToolError("file not found: %s" % path)
    app.load_ini(path)
    app.refresh_sections()
    return {"loaded": path, "sections": [s["name"] for s in _state().ini_sections]}, None


def t_get_parameters(args):
    section = (_arg(args, "section", "string") or "").lower()
    include_defaults = _arg(args, "include_defaults", "boolean", False)
    rows = []
    for sec in _state().ini_sections:
        if section and sec["name"] != section:
            continue
        for k in sec["keys"]:
            if k["set"] or include_defaults:
                rows.append({"section": sec["name"], "key": k["key"], "value": k["value"] if k["set"] else None,
                             "code_default": k["default"], "type": k["type"], "status": k["status"]})
                for name in ("description", "choices", "value_doc"):
                    if k.get(name):
                        rows[-1][name] = k[name]
    if section and include_defaults and not rows:
        # a section absent from the ini: what the code reads in it
        model = app.core.ini_model(_state().ini_text or "")
        for (s, k), entry in sorted(app.code_parameters().items()):
            if s == section:
                rows.append({"section": s, "key": k, "value": None, "code_default": entry["default"],
                             "type": entry["type"], "status": "default"})
                if app.core.describe(entry, s, k, model):
                    rows[-1]["description"] = app.core.describe(entry, s, k, model)
                if app.core.choices_for(entry, model):
                    rows[-1]["choices"] = ", ".join(app.core.choices_for(entry, model))
    return {"ini_path": _state().ini_path, "parameters": rows}, None


def t_set_parameters(args):
    changes = args.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ToolError("'changes' must be a non-empty list")
    text = _state().ini_text or ""
    done, unknown = [], []
    code = app.code_parameters()
    for c in changes:
        if not isinstance(c, dict):
            raise ToolError("each change must be an object")
        section = _arg(c, "section", "string", required=True).strip()
        key = _arg(c, "key", "string", required=True).strip()
        value = c.get("value")
        if value is None:
            text = app.core.ini_remove(text, section, key)
            done.append("%s.%s removed" % (section, key))
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        text = app.core.ini_set(text, section, key, str(value))
        done.append("%s.%s = %s" % (section, key, value))
        if app.core.classify(code, section.lower(), key.lower())[1] == app.core.STATUS_UNKNOWN:
            unknown.append("%s.%s" % (section, key))
    _state().ini_text = text
    app.notify("Assistant : " + "; ".join(done)[:200], "info")
    return {"applied": done, "keys_unknown_to_code": unknown,
            "note": "editor only: run() uses these values, save_ini() writes the file"}, None


def t_get_ini_text(args):
    return {"ini_path": _state().ini_path, "text": _state().ini_text or ""}, None


def t_set_ini_text(args):
    _state().ini_text = _arg(args, "text", "string", required=True)
    app.refresh_sections()
    return {"sections": [s["name"] for s in _state().ini_sections], "unknown_keys": _state().ini_unknown}, None


def t_save_ini(args):
    path = _arg(args, "path", "string")
    if path:
        _state().ini_path = os.path.abspath(os.path.expanduser(path))
    if not _state().ini_path:
        raise ToolError("no ini path: give 'path'")
    app.save_ini()
    return {"saved": _state().ini_path}, None


def t_update_settings(args):
    extra = sorted(set(args) - set(AGENT_SETTINGS))
    if extra:
        raise ToolError("cannot change %s: only %s" % (extra, sorted(AGENT_SETTINGS)))
    changed = {}
    for name, kind in AGENT_SETTINGS.items():
        if args.get(name) is None:
            continue
        value = _arg(args, name, kind)
        if name == "dim" and value not in app.core.DIMS:
            raise ToolError("dim must be one of %s" % app.core.DIMS)
        if name == "launcher" and value not in app.core.LAUNCHERS:
            raise ToolError("launcher must be one of %s" % app.core.LAUNCHERS)
        if name == "build_launcher" and value not in app.core.BUILD_LAUNCHERS:
            raise ToolError("build_launcher must be one of %s" % app.core.BUILD_LAUNCHERS)
        if name.startswith("kokkos_"):
            opts = app.core.kokkos_options(app.current_settings().source)
            backend = args.get("kokkos_backend") or app.current_settings().kokkos_backend
            allowed = {"kokkos_backend": opts["backends"],
                       "kokkos_arch_host": [""] + [n for n, _ in opts["host"]],
                       "kokkos_arch_gpu": [""] + [n for n, _ in opts.get(backend, [])]}[name]
            if value not in allowed:
                raise ToolError("%s must be one of %s" % (name, allowed))
        if name == "kokkos_backend":
            app.select_backend(value)  # with the environment, CMake options and Slurm lines of that backend
        else:
            _state()["s_" + name] = value
        changed[name] = value
    return {"changed": changed, "settings": _settings_dict()}, None


def t_build(args):
    ok, msg = app.driver.start_build(app.current_settings(), configure=_arg(args, "configure", "boolean", False))
    if not ok:
        raise ToolError(msg)
    app.update_jobs()
    app.notify("Assistant : " + msg, "info")
    return {"started": msg, "hint": "wait_for_job('build') then get_log('build')"}, None


def t_run(args):
    before = app.driver.jobs.get("run")
    app.canop_campaign.launch_editor_run()  # relaunches in place the run bound to the editor
    job = app.driver.jobs.get("run")
    if job is None or job is before or not job.active:
        raise ToolError(_state().msg_text or "the run did not start (load the ini in a campaign first)")
    return {"started": _state().msg_text, "run_dir": job.cwd,
            "hint": "wait_for_job('run'), get_log('run'), open_results()"}, None


def t_stop(args):
    msg = app.driver.stop()
    app.update_jobs()
    return {"result": msg}, None


def t_get_log(args):
    kind = _arg(args, "kind", "string", "run")
    if kind not in ("run", "build"):
        raise ToolError("kind must be 'run' or 'build'")
    lines = max(1, min(_arg(args, "lines", "integer", 80), 2000))
    job = app.driver.jobs.get(kind)
    if job is None:
        return {"kind": kind, "state": "not started", "log": ""}, None
    text = app.read_tail(job.log, 400000).splitlines()[-lines:]
    return {"kind": kind, "state": job.state, "log_file": job.log, "log": "\n".join(text)}, None


def t_open_results(args):
    app.results.forget()
    app.load_results(go_last=True, reset_camera=True, quiet=True)
    if not _state().has_data:
        raise ToolError("no results found in %s" % app.current_settings().run_directory(app.run_name()))
    return t_get_status({})[0]["results"], None


def t_set_view(args):
    st = _state()
    _require_data()
    if args.get("field") is not None:
        field = _arg(args, "field", "string")
        if field not in (st.fields or []):
            raise ToolError("unknown field %r, available: %s" % (field, st.fields))
        st.field = field
    if args.get("time_index") is not None:
        st.time_index = _time_index(args, 0)
    if args.get("preset") is not None:
        preset = _arg(args, "preset", "string")
        if preset not in MPL_CMAPS:
            raise ToolError("preset must be one of %s" % list(MPL_CMAPS))
        st.preset = preset
    for name in ("show_edges", "auto_range", "show_arrows"):
        if args.get(name) is not None:
            st[name] = _arg(args, name, "boolean")
    if args.get("arrow_density") is not None:
        density = _arg(args, "arrow_density", "integer")
        if not 2 <= density <= 200:
            raise ToolError("arrow_density must be in [2, 200]")
        st.arrow_density = density
    if args.get("color_range") is not None:
        cr = args["color_range"]
        if not (isinstance(cr, list) and len(cr) == 2 and all(isinstance(v, (int, float)) for v in cr)):
            raise ToolError("color_range must be [min, max]")
        st.auto_range = False
        st.color_range = [float(cr[0]), float(cr[1])]
    if args.get("view_mode") is not None:
        mode = _arg(args, "view_mode", "string")
        if mode not in ("slice", "surface"):
            raise ToolError("view_mode must be 'slice' or 'surface'")
        st.view_mode = mode
    if args.get("slice_axis") is not None:
        axis = _arg(args, "slice_axis", "string")
        if axis not in ("x", "y", "z"):
            raise ToolError("slice_axis must be x, y or z")
        st.slice_axis = axis
    if args.get("slice_pos") is not None:
        pos = _arg(args, "slice_pos", "number")
        if not 0 <= pos <= 1:
            raise ToolError("slice_pos must be in [0, 1]")
        st.slice_pos = pos
    app.update_view()  # so that the returned color range is the new one
    return t_get_status({})[0]["view"], None


def _current_polydata():
    """Return the polydata of the current view, the axes of its plane and a label of the cut.

    In 3D it is cut by the slice plane, also in surface mode, which has no 2D picture.
    """
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter

    st = _state()
    data = app.results.dataset(st.time_index)
    if data is None:
        raise ToolError("cannot read the results")
    b = data.GetBounds()
    if b[5] - b[4] > 0:
        axis = "xyz".index(st.slice_axis)
        origin = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
        origin[axis] = b[2 * axis] + float(st.slice_pos) * (b[2 * axis + 1] - b[2 * axis])
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        plane = vtkPlane()
        plane.SetOrigin(origin)
        plane.SetNormal(normal)
        cut = vtkCutter()
        cut.SetCutFunction(plane)
        cut.GenerateTrianglesOff()
        cut.SetInputData(data)
        cut.Update()
        return cut.GetOutput(), [i for i in range(3) if i != axis], "%s = %.4g" % ("xyz"[axis], origin[axis])
    f = vtkDataSetSurfaceFilter()
    f.SetInputData(data)
    f.Update()
    return f.GetOutput(), [0, 1], ""


def render_view_png(width=1000):
    """Return a PNG of the current field, drawn with matplotlib (no OpenGL needed), and its description."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from vtkmodules.util.numpy_support import vtk_to_numpy

    st = _state()
    _require_data()
    poly, dims, cut_label = _current_polydata()
    field = st.field
    arr = poly.GetCellData().GetArray(field) if field else None
    if poly.GetNumberOfCells() == 0 or arr is None:
        raise ToolError("nothing to draw (empty slice or unknown field)")
    pts = vtk_to_numpy(poly.GetPoints().GetData())[:, dims]
    cells = poly.GetPolys()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())
    conn = vtk_to_numpy(cells.GetConnectivityArray())
    verts = [pts[conn[offsets[i]:offsets[i + 1]]] for i in range(len(offsets) - 1)]
    values = vtk_to_numpy(arr).astype(float)
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=1)
    if st.auto_range:
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    else:
        lo, hi = map(float, st.color_range)
    (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
    fig_w = width / 100.0
    aspect = (ymax - ymin) / max(xmax - xmin, 1e-30)
    fig, ax = plt.subplots(figsize=(fig_w, min(max(fig_w * aspect * 0.85, 3.0), 3 * fig_w)), dpi=100)
    pc = PolyCollection(verts, array=values, cmap=MPL_CMAPS.get(st.preset, "coolwarm"),
                        edgecolors="k" if st.show_edges else "face",
                        linewidths=0.1 if st.show_edges else 0.0)
    pc.set_clim(lo, hi if hi > lo else lo + 1e-12)
    ax.add_collection(pc)
    app.canop_view.draw_overlays_mpl(ax, dims)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("xyz"[dims[0]])
    ax.set_ylabel("xyz"[dims[1]])
    t = app.results.times[min(int(st.time_index), len(app.results.times) - 1)]
    ax.set_title("%s   t = %.6g   %s" % (field, t, cut_label))
    fig.colorbar(pc, ax=ax, shrink=0.8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue(), {"field": field, "time": t, "color_range": [lo, hi], "cut": cut_label}


def t_get_view_image(args):
    view_args = {k: v for k, v in args.items() if k != "width"}
    if view_args:
        t_set_view(view_args)
    width = max(300, min(_arg(args, "width", "integer", 1000), 2000))
    png, info = render_view_png(width)
    return info, png


def _cell_measure(data):
    """Return the area (2D) or volume (3D) of each cell, and the name of the measure."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

    b = data.GetBounds()
    three_d = b[5] - b[4] > 0
    f = vtkCellSizeFilter()
    f.SetInputData(data)
    f.ComputeVertexCountOff()
    f.ComputeLengthOff()
    f.SetComputeArea(not three_d)
    f.SetComputeVolume(three_d)
    f.Update()
    name = "Volume" if three_d else "Area"
    return vtk_to_numpy(f.GetOutput().GetCellData().GetArray(name)), name.lower()


def t_field_statistics(args):
    from vtkmodules.util.numpy_support import vtk_to_numpy

    st = _state()
    _require_data()
    field = _arg(args, "field", "string") or st.field
    index = _time_index(args, int(st.time_index))
    data = app.results.dataset(index)
    arr = data.GetCellData().GetArray(field)
    if arr is None:
        raise ToolError("unknown field %r, available: %s" % (field, st.fields))
    v = vtk_to_numpy(arr).astype(float)
    if v.ndim > 1:
        v = np.linalg.norm(v, axis=1)
    w, measure = _cell_measure(data)
    out = {
        "field": field,
        "time": app.results.times[index],
        "time_index": index,
        "n_cells": int(v.size),
        "min": float(np.nanmin(v)),
        "max": float(np.nanmax(v)),
        "mean": float(np.nanmean(v)),
        "weighted_mean": float(np.nansum(v * w) / np.sum(w)),
        "integral": float(np.nansum(v * w)),
        "domain_" + measure: float(np.sum(w)),
        "percentiles": {str(p): float(np.nanpercentile(v, p)) for p in (1, 25, 50, 75, 99)},
        "nan_count": int(np.isnan(v).sum()),
    }
    level = data.GetCellData().GetArray("level")
    if level is not None:
        lv, counts = np.unique(vtk_to_numpy(level).astype(int), return_counts=True)
        out["cells_per_amr_level"] = {str(k): int(c) for k, c in zip(lv, counts)}
    return out, None


def t_sample_line(args):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersCore import vtkProbeFilter
    from vtkmodules.vtkFiltersSources import vtkLineSource

    st = _state()
    _require_data()
    field = _arg(args, "field", "string") or st.field
    ends = []
    for name in ("start", "end"):
        p = args.get(name)
        if not (isinstance(p, list) and len(p) in (2, 3) and all(isinstance(c, (int, float)) for c in p)):
            raise ToolError("%s must be [x, y] or [x, y, z]" % name)
        ends.append([float(c) for c in p] + [0.0] * (3 - len(p)))
    npts = max(2, min(_arg(args, "n", "integer", 200), 5000))
    line = vtkLineSource()
    line.SetPoint1(ends[0])
    line.SetPoint2(ends[1])
    line.SetResolution(npts - 1)
    probe = vtkProbeFilter()
    probe.SetInputConnection(line.GetOutputPort())
    probe.SetSourceData(app.results.dataset(st.time_index))
    probe.Update()
    out = probe.GetOutput()
    arr = out.GetPointData().GetArray(field)
    if arr is None:
        raise ToolError("unknown field %r" % field)
    valid = vtk_to_numpy(out.GetPointData().GetArray("vtkValidPointMask")).astype(bool)
    vals = vtk_to_numpy(arr).astype(float)
    if vals.ndim > 1:
        vals = np.linalg.norm(vals, axis=1)
    s = np.linspace(0.0, 1.0, npts)
    return {
        "field": field,
        "time": app.results.times[int(st.time_index)],
        "start": ends[0],
        "end": ends[1],
        "s": [round(float(x), 6) for x in s[valid]],
        "values": [float("%.8g" % x) for x in vals[valid]],
        "points_outside_domain": int((~valid).sum()),
    }, None


async def t_wait_for_job(args):
    kind = _arg(args, "kind", "string", "run")
    if kind not in ("run", "build"):
        raise ToolError("kind must be 'run' or 'build'")
    timeout = max(1, min(_arg(args, "timeout_s", "integer", 300), 1800))
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = app.driver.jobs.get(kind)
        if job is None:
            return {"kind": kind, "state": "not started"}, None
        if not job.active:
            break
        await asyncio.sleep(2)
    with app.state:
        app.update_jobs()
    job = app.driver.jobs[kind]
    return {"kind": kind, "state": job.state, "waited_s": round(time.time() - t0, 1),
            "log_tail": "\n".join(app.read_tail(job.log, 20000).splitlines()[-15:])}, None


# --------------------------------------------------------------------------
# campaigns (signac / signac-flow projects, see canop_campaign)
# --------------------------------------------------------------------------

# limits of the campaigns driven by an agent: Execution panel (camp_max_*), user-only settings


def _campaign(args):
    """Name of an existing campaign given in `args`; raise ToolError otherwise."""
    name = _arg(args, "name", "string", required=True)
    if name not in app.canop_campaign.campaign_names():
        raise ToolError("unknown campaign %r, existing: %s" % (name, app.canop_campaign.campaign_names()))
    return name


def t_list_campaigns(args):
    c = app.canop_campaign
    return {"campaigns": [c.summary(n, with_runs=False) for n in c.campaign_names()],
            "root": c.root()}, None


def t_campaign_status(args):
    return app.canop_campaign.summary(_campaign(args)), None


def t_create_campaign(args):
    c = app.canop_campaign
    name = _arg(args, "name", "string", required=True)
    base = _arg(args, "base", "string", "editor")
    sweep = _sweep_text(args.get("sweep"))
    try:
        n_runs = len(list(c.state_points(c.parse_sweep(sweep))))
    except ValueError as err:
        raise ToolError(str(err)) from err
    limit = app.current_settings().camp_max_runs
    if n_runs > limit and not _arg(args, "confirmed_by_user", "boolean", False):
        raise ToolError("%d runs, more than %d (limit of the Execution panel): ask the user to confirm, then "
                        "call again with confirmed_by_user=true" % (n_runs, limit))
    if base == "editor":
        text, path = _state().ini_text or "", _state().ini_path or ""
    else:
        path = base if os.path.isabs(base) else os.path.join(app.current_settings().source, base)
        if not os.path.isfile(path):
            raise ToolError("base ini not found: %s (use list_examples, or 'editor')" % path)
        with open(path, encoding="utf-8", errors="replace") as fd:
            text = fd.read()
    ok, msg, _ = c.create_campaign(name, text, path, sweep)
    if not ok:
        raise ToolError(msg)
    _state().camp_names = c.campaign_names()
    _state().camp_name = name
    c.refresh()
    app.notify("Assistant : " + msg, "success")
    return dict(c.summary(name), message=msg,
                hint="submit_campaign to run them (sbatch), campaign_status to follow"), None


def _sweep_text(sweep):
    """Sweep as lines 'section.key = v1, v2', from such text or from {'section.key': [v1, v2]}."""
    if isinstance(sweep, dict):
        lines = []
        for key, values in sweep.items():
            values = values if isinstance(values, list) else [values]
            lines.append("%s = %s" % (key, ", ".join(str(v) for v in values)))
        sweep = "\n".join(lines)
    if not isinstance(sweep, str) or not sweep.strip():
        raise ToolError("sweep: {'section.key': [v1, v2], ...} or 'section.key = v1, v2' lines")
    return sweep


def t_add_runs(args):
    c = app.canop_campaign
    name = _campaign(args)
    text = _sweep_text(args.get("sweep"))
    n_now = c.summary(name, with_runs=False)["n_runs"]
    n_new = len(list(c.state_points(c.parse_sweep(text))))
    limit = app.current_settings().camp_max_runs
    if n_now + n_new > limit and not _arg(args, "confirmed_by_user", "boolean", False):
        raise ToolError("the campaign would have up to %d runs, more than %d (limit of the Execution panel): ask "
                        "the user to confirm, then call again with confirmed_by_user=true" % (n_now + n_new, limit))
    ok, msg, new = c.add_runs(name, text)
    if not ok:
        raise ToolError(msg)
    c.refresh()
    app.notify("Assistant : " + msg, "success")
    return {"added": [i[:8] for i in new], "message": msg,
            "hint": "submit_campaign to run the new prepared runs, then wait_campaign"}, None


async def t_wait_campaign(args):
    """Wait until no run of the campaign is queued or running, or until the timeout."""
    c = app.canop_campaign
    name = _campaign(args)
    timeout = max(10, min(_arg(args, "timeout_s", "integer", 900), 1800))
    loop = asyncio.get_running_loop()
    start = time.time()
    while True:
        c._slurm["time"] = 0.0
        info = await loop.run_in_executor(None, c.summary, name)
        alive = info["states"].get("en file", 0) + info["states"].get("en cours", 0)
        if not alive or time.time() - start > timeout:
            break
        await asyncio.sleep(15)
    if not alive:  # metrics of the finished runs (signac-flow), then the final state
        await loop.run_in_executor(None, lambda: c.flow(name, "run", "-o", "metrics"))
        info = await loop.run_in_executor(None, c.summary, name)
    with app.state:
        c.refresh()
    return dict(info, waited_s=round(time.time() - start), done=not alive,
                hint=None if not alive else "still running: call wait_campaign again"), None


def t_submit_campaign(args):
    c = app.canop_campaign
    name = _campaign(args)
    _, rows = c.jobs_table(name)
    prepared = [r["id"] for r in rows if r["state"] == "préparé"]
    problems = c.check_limits(name, prepared)
    if problems and not _arg(args, "confirmed_by_user", "boolean", False):
        raise ToolError("limits of the Execution panel exceeded: %s. Tell the user, and call again with "
                        "confirmed_by_user=true only if they agree" % "; ".join(problems))
    ok, msg, n = c.submit_campaign(name)
    c.refresh()
    app.notify("Assistant : " + msg, "success" if ok else "error")
    if not ok:
        raise ToolError(msg)
    return {"submitted": n, "message": msg, "hint": "campaign_status to follow (states, Slurm jobs, metrics)"}, None


def t_stop_campaign(args):
    c = app.canop_campaign
    ok, msg, n = c.stop_named(_campaign(args))
    c.refresh()
    app.notify("Assistant : " + msg, "warning" if ok else "error")
    if not ok:
        raise ToolError(msg)
    return {"stopped": n, "message": msg}, None


def t_show_run(args):
    c = app.canop_campaign
    name = _campaign(args)
    job_id = c.find_job(name, _arg(args, "run", "string", required=True))
    if job_id is None:
        raise ToolError("no single run of %s starts with %r" % (name, args.get("run")))
    tab = _arg(args, "tab", "string", "view")
    if tab not in ("view", "logs", "params", "campaign"):
        raise ToolError("tab must be view, logs, params or campaign")
    c.show_job(name, job_id, tab)
    return {"shown": "%s / %s" % (name, job_id[:8]), "tab": tab,
            "hint": "the view tools (set_view, get_view_image, field_statistics) now work on this run"}, None


# --------------------------------------------------------------------------
# tool table: (name, description, JSON schema of the arguments, function),
# served by the MCP server and listed by the MCP bridge
# --------------------------------------------------------------------------


def _obj(props=None, required=None):
    """JSON schema of an object with these properties and no others."""
    schema = {"type": "object", "properties": props or {}, "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


_VIEW_PROPS = {
    "field": {"type": "string"},
    "time_index": {"type": "integer", "description": "negative counts from the last time"},
    "preset": {"type": "string", "enum": list(MPL_CMAPS)},
    "show_edges": {"type": "boolean", "description": "draw the AMR mesh"},
    "show_arrows": {"type": "boolean",
                    "description": "draw arrows of the velocity in the plane (2D domain or 3D slice)"},
    "arrow_density": {"type": "integer", "description": "number of arrows along the longest side"},
    "auto_range": {"type": "boolean"},
    "color_range": {"type": "array", "items": {"type": "number"}},
    "view_mode": {"type": "string", "enum": ["slice", "surface"]},
    "slice_axis": {"type": "string", "enum": ["x", "y", "z"]},
    "slice_pos": {"type": "number", "description": "0..1 across the domain"},
}

TOOLS = [
    ("get_status",
     "State of canoP studio: build/run settings and states, executable, ini file, loaded results "
     "(times, fields) and view settings. Call it first.",
     _obj(), t_get_status),
    ("list_examples",
     "List the ini parameter files shipped with canoP (settings/, paths relative to the sources) with their "
     "model of the physics (simulation.model); model: only those of this model.",
     _obj({"model": {"type": "string", "enum": PHYSICS_MODELS}}), t_list_examples),
    ("load_ini",
     "Load an ini parameter file into the editor (absolute path, or relative to the canoP sources). "
     "Unsaved edits are replaced.",
     _obj({"path": {"type": "string"}}, ["path"]), t_load_ini),
    ("get_parameters",
     "Parameters of the ini in the editor, with the default value and type read in the sources (C++ and the "
     "physics in Python: the parameters of every option, e.g. blast.radius) and whether the code reads each "
     "key; description: the role of the key; choices: the valid values of an option for the model of the ini "
     "(physics.initial_condition, ...), value_doc: the summary of the file of its value. "
     "include_defaults also lists unset keys the code reads.",
     _obj({"section": {"type": "string"}, "include_defaults": {"type": "boolean"}}), t_get_parameters),
    ("set_parameters",
     "Set or remove (value null) ini keys in the editor; comments and layout are kept. The file on disk "
     "changes only with save_ini.",
     _obj({"changes": {"type": "array", "items": _obj(
         {"section": {"type": "string"}, "key": {"type": "string"},
          "value": {"type": ["string", "number", "boolean", "null"]}}, ["section", "key", "value"])}},
         ["changes"]), t_set_parameters),
    ("get_ini_text", "Full text of the ini in the editor.", _obj(), t_get_ini_text),
    ("set_ini_text", "Replace the whole text of the ini in the editor.",
     _obj({"text": {"type": "string"}}, ["text"]), t_set_ini_text),
    ("save_ini", "Write the editor to the ini file, or to 'path' (which becomes the current file).",
     _obj({"path": {"type": "string"}}), t_save_ini),
    ("update_settings",
     "Change build/run settings: dim (2 or 3: executable canoP_2d or canoP_3d), build_dir, run_dir, launcher "
     "(direct, mpirun, srun, sbatch), nprocs, omp_threads, build_jobs, build_launcher (direct: build on this "
     "node; sbatch: a Slurm job on a compute node with build_jobs cores), kokkos_backend (OpenMP, Cuda or HIP: "
     "the shared Kokkos that canoP builds; each backend and architecture has its own build directory: build "
     "it before running; the environment, CMake options, Slurm lines of the runs and GPU architecture switch "
     "with it), kokkos_arch_host, kokkos_arch_gpu (Kokkos_ARCH name, required for Cuda and HIP, e.g. AMPERE80 "
     "for an A100, AMD_GFX90A for an MI250X), "
     "gpus_per_task. Shell fields (modules, Python environment, cmake options, slurm lines of the runs and "
     "of the build) and the campaign limits are user-only.",
     _obj({k: {"type": v} for k, v in AGENT_SETTINGS.items()}), t_update_settings),
    ("build", "Start building the solver of the current dimension, canoP_2d or canoP_3d (configures first if "
     "needed), on this node or as a Slurm job (build_launcher). Returns at once.",
     _obj({"configure": {"type": "boolean"}}), t_build),
    ("run",
     "Start the solver with the ini in the editor, in the run directory, with the current launcher. Returns "
     "at once. Keep runs small with the 'direct' launcher: it runs on a shared login node.",
     _obj(), t_run),
    ("stop", "Stop the running build or run (or cancel the Slurm job).", _obj(), t_stop),
    ("wait_for_job", "Wait until the build or run finishes (or timeout_s, max 1800) and return its state.",
     _obj({"kind": {"type": "string", "enum": ["run", "build"]}, "timeout_s": {"type": "integer"}}),
     t_wait_for_job),
    ("get_log", "Last lines of the build or run log.",
     _obj({"kind": {"type": "string", "enum": ["run", "build"]}, "lines": {"type": "integer"}}), t_get_log),
    ("open_results", "Open (or reload) the outputs of the current run directory in the view, at the last time.",
     _obj(), t_open_results),
    ("set_view", "Change the view shown to the user (field, time, color map, mesh, 3D slice).",
     _obj(_VIEW_PROPS), t_set_view),
    ("get_view_image",
     "PNG image of the current view (2D field, or the slice in 3D), after applying the optional view "
     "arguments. Use it to look at the results.",
     _obj({**_VIEW_PROPS, "width": {"type": "integer"}}), t_get_view_image),
    ("field_statistics",
     "Statistics of a field at a time: min, max, mean, area/volume weighted mean and integral, percentiles, "
     "cells per AMR level.",
     _obj({"field": {"type": "string"}, "time_index": {"type": "integer"}}), t_field_statistics),
    ("sample_line", "Values of a field along a segment from start to end (n points), at the current time.",
     _obj({"field": {"type": "string"}, "start": {"type": "array", "items": {"type": "number"}},
           "end": {"type": "array", "items": {"type": "number"}}, "n": {"type": "integer"}},
          ["start", "end"]), t_sample_line),
    ("list_campaigns", "Campaigns (signac projects in <sources>/_campaigns): sweep, number of runs, states. "
     "'hors-campagne' holds the runs of the Run tab.", _obj(), t_list_campaigns),
    ("campaign_status", "Runs of a campaign: parameters, state (préparé, en file, en cours, terminé, interrompu, "
     "échoué), outputs, Slurm job, metrics of the finished runs (final time, Mcell-updates/s, *.npy diagnostics).",
     _obj({"name": {"type": "string"}}, ["name"]), t_campaign_status),
    ("create_campaign", "Make a campaign: a base ini ('editor', an example path from list_examples, or an "
     "absolute path) and a sweep, cartesian product of the values, e.g. {'amr.max_refine': [5, 6, 7]}. "
     "Execution settings may vary too, keys launch.nprocs, launch.omp_threads, launch.nodes, launch.time "
     "(Slurm time), launch.partition (not written in the ini). The runs are prepared, not submitted. More runs "
     "than the limit of the Execution panel needs confirmed_by_user=true.",
     _obj({"name": {"type": "string", "description": "letters, digits, - and _"},
           "base": {"type": "string", "description": "'editor' (default), example path or absolute ini path"},
           "sweep": {"description": "{'section.key': [values]} or 'section.key = v1, v2' lines",
                     "anyOf": [{"type": "object"}, {"type": "string"}]},
           "confirmed_by_user": {"type": "boolean"}}, ["name", "sweep"]), t_create_campaign),
    ("submit_campaign", "Submit the prepared runs of a campaign to Slurm with signac-flow (python project.py "
     "submit), each with its execution settings (launch.* of its state point, else the studio's; sbatch only). "
     "Beyond the limits of the Execution panel (runs per submission, nodes and cores per run, core-hours "
     "requested) it refuses and says why: ask the user, then confirmed_by_user=true.",
     _obj({"name": {"type": "string"}, "confirmed_by_user": {"type": "boolean"}}, ["name"]), t_submit_campaign),
    ("add_runs", "Add runs to an existing sweep campaign (e.g. the next resolution of a convergence study): "
     "cartesian product of the values (launch.* keys allowed, see create_campaign), runs already there are "
     "skipped. Prepared, not submitted. A campaign growing beyond the limit of the Execution panel needs "
     "confirmed_by_user=true.",
     _obj({"name": {"type": "string"},
           "sweep": {"description": "{'section.key': [values]} or 'section.key = v1, v2' lines",
                     "anyOf": [{"type": "object"}, {"type": "string"}]},
           "confirmed_by_user": {"type": "boolean"}}, ["name", "sweep"]), t_add_runs),
    ("wait_campaign", "Wait until no run of the campaign is queued or running (at most timeout_s, default 900, "
     "max 1800), compute the metrics of the finished runs, and return the campaign (states, metrics, elapsed_s "
     "of each run). Call it again if done is false.",
     _obj({"name": {"type": "string"}, "timeout_s": {"type": "integer"}}, ["name"]), t_wait_campaign),
    ("stop_campaign", "Cancel (scancel) the runs of a campaign still queued or running; their files stay.",
     _obj({"name": {"type": "string"}}, ["name"]), t_stop_campaign),
    ("show_run", "Make a run of a campaign the run of the studio: its ini in the Run tab, its log in the Journal, "
     "its outputs in the Visualisation (the view tools then work on it).",
     _obj({"name": {"type": "string"}, "run": {"type": "string", "description": "run id or its first characters"},
           "tab": {"type": "string", "enum": ["view", "logs", "params", "campaign"]}}, ["name", "run"]),
     t_show_run),
]
_HANDLERS = {name: fn for name, _, _, fn in TOOLS}


async def call_tool(name, args):
    """Run a tool; return (text, PNG bytes or None, is_error)."""
    fn = _HANDLERS.get(name)
    if fn is None:
        return "unknown tool %r" % name, None, True
    if not isinstance(args, dict):
        return json.dumps({"INVALID_JSON": json.dumps(args, default=str)}), None, True
    try:
        if asyncio.iscoroutinefunction(fn):
            data, png = await fn(args)
        else:
            with app.state:
                data, png = fn(args)
        return json.dumps(data, default=str), png, False
    except ToolError as err:
        return str(err), None, True
    except Exception as err:  # reported to the model, never kills the server
        return "%s: %s" % (type(err).__name__, err), None, True


# --------------------------------------------------------------------------
# MCP server
# --------------------------------------------------------------------------


class _BearerAuth:
    """ASGI middleware: the token is required on every HTTP request."""

    def __init__(self, inner, token):
        self.inner = inner
        self.expected = ("Bearer " + token).encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not secrets.compare_digest(auth, self.expected):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"Unauthorized"})
                return
        await self.inner(scope, receive, send)


def mcp_token():
    """Token of the MCP server, kept in a file so that the configuration of the clients survives restarts."""
    path = os.path.join(app.CONFIG_DIR, "mcp_token")
    try:
        with open(path, encoding="utf-8") as fd:
            token = fd.read().strip()
        if token:
            return token
    except OSError:
        pass
    token = secrets.token_urlsafe(32)
    os.makedirs(app.CONFIG_DIR, mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(token)
    return token


def build_mcp_app(token):
    """ASGI application of the MCP server, behind the bearer token check."""
    import mcp_types as types
    from mcp.server.lowlevel import Server

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=name, description=desc, input_schema=schema) for name, desc, schema, _ in TOOLS
        ])

    async def handle_call(ctx, params):
        text, png, is_error = await call_tool(params.name, params.arguments or {})
        content = [types.TextContent(type="text", text=text)]
        if png is not None:
            content.append(types.ImageContent(type="image", data=base64.b64encode(png).decode(),
                                              mime_type="image/png"))
        return types.CallToolResult(content=content, is_error=is_error)

    server = Server("canop-studio", instructions=SYSTEM_PROMPT, on_list_tools=list_tools,
                    on_call_tool=handle_call)
    return _BearerAuth(server.streamable_http_app(host="127.0.0.1"), token)


async def serve_mcp(port, token):
    """Serve the MCP server on 127.0.0.1:`port` with uvicorn."""
    import uvicorn

    class _Server(uvicorn.Server):
        def capture_signals(self):  # leave Ctrl-C to trame
            return contextlib.nullcontext()

    config = uvicorn.Config(build_mcp_app(token), host="127.0.0.1", port=port, log_level="warning",
                            lifespan="on")
    await _Server(config).serve()


def install(application, mcp_port):
    """Register the MCP server, started with the trame server; return the MCP token."""
    global app
    app = application
    st, ctrl = app.state, app.ctrl
    token = mcp_token()
    st.mcp_command = (
        "claude mcp add --transport http canop-studio http://127.0.0.1:%d/mcp "
        "--header \"Authorization: Bearer $(cat %s)\"" % (mcp_port, os.path.join(app.CONFIG_DIR, "mcp_token"))
    )

    @ctrl.add("on_server_ready")
    def _start_mcp(**_):
        asyncio.ensure_future(serve_mcp(mcp_port, token))

    return token
