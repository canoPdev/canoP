# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""canoP studio: a trame web application to edit, build, run and visualise canoP simulations.

It edits parameter files, builds canoP, launches runs and campaigns, and shows their results. Start
it with tools/trame/canop-studio (see tools/trame/README.md). The meshes are rendered in the browser
(vtk.js): the server needs no GPU and no OpenGL, which suits cluster login nodes.

This module holds the trame server, its state and the main interface. canop_campaign, canop_view,
canop_fields, canop_journal and canop_analysis are reloaded when saved (reload_fields);
canop_assistant is the MCP server for AI agents.
"""

import asyncio
import glob
import json
import os
import secrets
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import canop_core as core  # noqa: E402
import canop_i18n as i18n  # noqa: E402
from canop_i18n import tr, tr_js  # noqa: E402
import canop_fields  # noqa: E402
import canop_analysis  # noqa: E402
import canop_campaign  # noqa: E402
import canop_journal  # noqa: E402
import canop_view  # noqa: E402

import numpy as np  # noqa: E402
from trame.app import get_server  # noqa: E402
from trame.ui.vuetify3 import SinglePageWithDrawerLayout  # noqa: E402
from trame.widgets import client, html  # noqa: E402
from trame.widgets import vtk as vtkw  # noqa: E402 (app.vtkw of the views)  # pylint: disable=unused-import
from trame.widgets import vuetify3 as v3  # noqa: E402
from trame_vtk.modules.vtk.serializers.mesh import mesh as serialize_mesh  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy  # noqa: E402
from vtkmodules.vtkCommonCore import vtkLogger  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkPlane  # noqa: E402
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline  # noqa: E402
from vtkmodules.vtkFiltersCore import vtkCutter, vtkExtractEdges, vtkThreshold  # noqa: E402
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter  # noqa: E402
from vtkmodules.vtkFiltersParallel import vtkMergeBlocks  # noqa: E402
from vtkmodules.vtkIOXdmf2 import vtkXdmfReader  # noqa: E402

from canop_launch import CONFIG_DIR, vscode_server_program  # noqa: E402  (CONFIG_DIR: in the clone or for the account)
SETTINGS_FILE = os.path.join(CONFIG_DIR, "settings.json")

# arrays written by kalypsso for debugging the mesh, hidden from the field list
TECHNICAL_ARRAYS = {
    "treeid", "reduced_orchard_key_global", "reduced_orchard_key_local",
    "full_orchard_key", "at_domain_border", "at_tree_border", "is_outside",
}

# vtk.js preset name -> CSS gradient used for the color legend
PRESETS = {
    "Cool to Warm": "#3b4cc0, #8db0fe, #dddddd, #f49a7b, #b40426",
    "Viridis (matplotlib)": "#440154, #3b528b, #21918c, #5ec962, #fde725",
    "Inferno (matplotlib)": "#000004, #57106e, #bc3754, #f98e09, #fcffa4",
    "Plasma (matplotlib)": "#0d0887, #7e03a8, #cc4778, #f89540, #f0f921",
    "Jet": "#00007f, #0000ff, #00ffff, #ffff00, #ff0000, #7f0000",
    "Rainbow Desaturated": "#474747, #000059, #00ffff, #008000, #ffff00, #ff6100, #6b0000, #e04d4d",
    "Black-Body Radiation": "#000000, #e64616, #e6e600, #ffffff",
    "Grayscale": "#000000, #ffffff",
}

server = get_server(client_type="vue3")
assistant = None  # canop_assistant, when the LLM/MCP part is enabled
state, ctrl = server.state, server.controller

SETTING_KEYS = list(core.Settings().to_dict())


# --------------------------------------------------------------------------
# settings persistence
# --------------------------------------------------------------------------


def load_settings():
    """Saved state of the studio, {"settings", "ini_path"}, or {}."""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as fd:
            data = json.load(fd)
    except (OSError, ValueError):
        data = {}
    return data


def save_settings():
    """Save the settings of the panel and the path of the ini to settings.json."""
    data = {"settings": current_settings().to_dict(), "ini_path": state.ini_path}
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fd:
            json.dump(data, fd, indent=1)
    except OSError:
        pass


def current_settings(**override):
    """Settings of the panel, with the fields of `override` replaced."""
    values = {k: state["s_" + k] for k in SETTING_KEYS}
    values.update(override)
    for k in ("build_jobs", "nprocs", "omp_threads", "camp_max_submit", "camp_max_runs", "camp_max_nodes",
              "camp_max_cores", "camp_max_core_hours", "gpus_per_task", "camp_max_gpus", "camp_max_gpu_hours"):
        try:
            values[k] = max(0, int(values[k]))
        except (TypeError, ValueError):
            values[k] = 0
    values["build_jobs"] = max(1, values["build_jobs"])
    values["nprocs"] = max(1, values["nprocs"])
    return core.Settings.from_dict(values)


def notify(text, color="info"):
    """Show a message in the snackbar of the page."""
    state.msg_text = text
    state.msg_color = color
    state.msg_show = True


# --------------------------------------------------------------------------
# parameter file
# --------------------------------------------------------------------------

_code_cache = {"dir": None, "params": {}, "cpp": {}, "physics": {}}


def code_parameters():
    """Parameters of the C++ sources and of the physics of the run in the editor.

    The physics is that of the campaign of the run (each campaign has its own physics/), else that
    of the sources. Each is scanned once; the button "Rescanner le code" scans again.
    """
    src = current_settings().source
    try:
        physics_root = canop_campaign.physics_root()
    except Exception:  # campaign module missing or without physics_root: the physics of the sources
        physics_root = src
    key = (src, physics_root)
    if _code_cache["dir"] != key:
        if not os.path.isdir(src):
            _code_cache["params"] = {}
        else:
            if src not in _code_cache["cpp"]:
                _code_cache["cpp"][src] = core.scan_cpp_parameters(src)
            for root in dict.fromkeys((physics_root, src)):  # the physics of the sources describes that of a campaign
                if root not in _code_cache["physics"]:
                    _code_cache["physics"][root] = core.scan_physics_parameters(root)[0]
            physics = core.fill_descriptions(_code_cache["physics"][physics_root], _code_cache["physics"][src])
            _code_cache["params"] = core.merge_physics_parameters(_code_cache["cpp"][src], physics)
        _code_cache["dir"] = key
    return _code_cache["params"]


def run_name():
    """Name of the run in the editor: that of its ini file, else its output prefix."""
    if state.ini_path:
        return os.path.splitext(os.path.basename(state.ini_path))[0]
    text = state.ini_text or ""
    return core.ini_get(text, "io", "output_prefix", "") or core.ini_get(text, "output", "outputPrefix", "") or \
        "canoP_run"


# The run shown in the Visualisation tab: the run of the editor, or another
# one chosen in the Runs tab (state.view_run = its directory).


def viewed_run_dir():
    """Directory of the run shown: state.view_run, else the run directory of the editor."""
    return state.view_run or current_settings().run_directory(run_name())


def viewed_run_ini():
    """Return (name, ini text) of the run shown."""
    if state.view_run:
        inis = sorted(glob.glob(os.path.join(glob.escape(state.view_run), "*.ini")))
        if inis:
            with open(inis[0], encoding="utf-8", errors="replace") as fd:
                return os.path.splitext(os.path.basename(inis[0]))[0], fd.read()
    return run_name(), state.ini_text or ""


@state.change("main_tab")
def on_main_tab(main_tab, **_):
    """Refresh the campaigns when the Campagne tab is shown."""
    if main_tab == "campaign":
        canop_campaign.refresh()


def view_run_label(view_run):
    """Name of the run shown in the top bar: <campaign> / <id> for a run of a campaign, else its directory."""
    parts = view_run.rstrip("/").split(os.sep) if view_run else []
    ic = parts[-1:] == ["condition_initiale"]  # the initial condition alone of a run (Run tab)
    if ic:
        parts = parts[:-1]
    name = ("%s / %s" % (parts[-3], parts[-1][:8]) if len(parts) > 3 and parts[-2] == "workspace"
            else (parts[-1] if parts else ""))
    return tr("%s / condition initiale") % name if ic else name


@state.change("view_run")
def on_view_run(view_run, **_):
    """Show another run: update its name and path, and load its results."""
    state.view_run_path = viewed_run_dir()
    state.view_run_name = view_run_label(view_run)
    results.forget()
    state.has_data = False
    state.time_values = []
    load_results(go_last=True, reset_camera=True, quiet=True)


def refresh_sections():
    """Update the structured view of the ini in the editor, and the known sections and keys."""
    code = code_parameters()
    text = state.ini_text or ""
    rows = core.parameter_rows(text, code, show_all=False)
    model = core.ini_model(text)
    by_section = {name: [] for name in core.ini_sections(text)}
    unknown = 0
    for section, key, value, entry, status in rows:
        if status == core.STATUS_UNKNOWN:
            unknown += 1
        by_section.setdefault(section, []).append(
            {
                "key": key,
                "value": value,
                "set": status != core.STATUS_DEFAULT,
                "default": entry["default"] if entry else "",
                "type": entry["type"] if entry else "",
                "status": status,
                "files": ", ".join(sorted(entry["files"])[:3]) if entry else "",
                "choices": ", ".join(core.choices_for(entry, model)),
                "description": core.describe(entry, section, key, model),
                "value_doc": core.value_summary(entry, model, value or (entry["default"] if entry else "")),
            }
        )
    state.ini_sections = [{"name": name, "keys": keys} for name, keys in by_section.items()]
    state.ini_unknown = unknown
    used = [(s, k) for (s, k), e in code.items() if s != "*" and e["type"] != "ignored"]
    state.code_sections = sorted({s for s, _ in used})
    keys = {}
    for s, k in used:
        keys.setdefault(s, []).append(k)
    state.code_keys = {s: sorted(v) for s, v in keys.items()}
    state.run_dir_resolved = current_settings().run_directory(run_name())
    if not state.view_run:
        state.view_run_path = state.run_dir_resolved


@state.change("ini_text")
def on_ini_text(ini_text, **_):
    """Mark the ini as modified and update the structured view."""
    state.ini_dirty = ini_text != state.ini_saved
    refresh_sections()


@ctrl.add("load_ini")
def load_ini(path=None):
    """Load an ini file into the editor; a relative path is relative to the sources."""
    path = os.path.expanduser(path or state.ini_path or "")
    if path and not os.path.isabs(path):
        path = os.path.join(current_settings().source, path)
    if not os.path.isfile(path):
        notify(tr("Fichier introuvable : %s") % path, "error")
        return
    with open(path, encoding="utf-8", errors="replace") as fd:
        text = fd.read()
    state.ini_path = path
    state.ini_saved = text
    state.ini_text = text
    state.ini_dirty = False
    state.view_run = ""
    save_settings()
    notify(tr("Chargé : %s") % path, "success")


@ctrl.add("load_example")
def load_example(rel):
    """Load an example ini, given relative to the sources."""
    if rel:
        load_ini(os.path.join(current_settings().source, rel))


@ctrl.add("save_ini")
def save_ini():
    """Write the ini of the editor to its path."""
    path = os.path.expanduser(state.ini_path or "")
    if not path:
        notify(tr("Indiquez un chemin pour le fichier ini"), "warning")
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fd:
            text = state.ini_text or ""
            fd.write(text if text.endswith("\n") else text + "\n")
    except OSError as err:
        notify(tr("Écriture impossible : %s") % err, "error")
        return
    state.ini_saved = state.ini_text
    state.ini_dirty = False
    save_settings()
    notify(tr("Enregistré : %s") % path, "success")


@ctrl.add("set_param")
def set_param(section, key, value):
    """Set section.key in the ini of the editor (an empty value adds no key)."""
    value = (value or "").strip()
    current = core.ini_get(state.ini_text or "", section, key)
    if current is None and value == "":
        return
    if current == value:
        return
    state.ini_text = core.ini_set(state.ini_text or "", section, key, value)


@ctrl.add("remove_param")
def remove_param(section, key):
    """Remove section.key from the ini of the editor."""
    state.ini_text = core.ini_remove(state.ini_text or "", section, key)


@ctrl.add("add_param")
def add_param():
    """Add the parameter typed in the editor, with the code default when no value is given."""
    section = (state.new_section or "").strip().lower()
    key = (state.new_key or "").strip()
    if not section or not key:
        notify(tr("Section et clé requises"), "warning")
        return
    value = state.new_value or ""
    if value == "":
        entry = code_parameters().get((section, key.lower()))
        if entry and entry["default"]:
            value = entry["default"].strip('"')
    state.ini_text = core.ini_set(state.ini_text or "", section, key, value)
    state.new_key = ""
    state.new_value = ""


@state.change(*["s_" + k for k in SETTING_KEYS])
def on_settings(**_):
    """Save the settings and update what depends on them."""
    save_settings()
    state.examples = core.example_inis(current_settings().source)
    state.executable = current_settings().executable() or ""
    state.run_dir_resolved = current_settings().run_directory(run_name())
    state.build_dir_resolved = current_settings().build
    state.kokkos_is_gpu = current_settings().gpu


# the backend whose environment, CMake options, Slurm lines and GPU architecture are shown (core.PROFILE_FIELDS)
_backend_shown = {"backend": None}


def select_backend(backend):
    """Make `backend` the current backend (Settings.switch_backend).

    The fields of the current backend are saved and those of `backend` are shown. Called when the
    menu changes, and by the agents (update_settings).
    """
    previous = _backend_shown["backend"]
    _backend_shown["backend"] = backend
    if previous is None or previous == backend:
        state.s_kokkos_backend = backend
        return
    s = current_settings(kokkos_backend=previous)
    s.switch_backend(backend)
    for k in core.PROFILE_FIELDS + ("backend_profiles", "kokkos_backend"):
        state["s_" + k] = getattr(s, k)


@state.change("s_kokkos_backend")
def on_backend(s_kokkos_backend, **_):
    """Switch backend when the menu changes."""
    select_backend(s_kokkos_backend)


_kokkos = {"options": None}  # core.kokkos_options of the sources, read by kokkos_choices


def kokkos_texts():
    """Menus of the Kokkos architectures and lines of the Slurm partitions, in the current language.

    {} until kokkos_choices has read the Kokkos sources (language_texts).
    """
    o = _kokkos["options"]
    if o is None:
        return {}
    none = [{"title": tr("aucune (défaut du compilateur)"), "value": ""}]
    return {
        "kokkos_arch_host_items": none + [{"title": "%s — %s" % (n, l), "value": n} for n, l in o["host"]],
        "kokkos_arch_gpu_items": {b: none + [{"title": "%s — %s" % (n, l), "value": n} for n, l in o.get(b, [])]
                                  for b in core.GPU_BACKENDS},
        "slurm_partitions": core.slurm_partitions_text(),  # sinfo is read once
    }


def kokkos_choices(source):
    """Fill the menus of the Kokkos backend and architectures, and the list of Slurm partitions.

    The architectures are read in the Kokkos sources.
    """
    _kokkos["options"] = core.kokkos_options(source)
    state.kokkos_backends = _kokkos["options"]["backends"]
    state.update(kokkos_texts())


@ctrl.add("rescan_code")
def rescan_code():
    """Scan the C++ sources and the physics again."""
    _code_cache.update(dir=None, cpp={}, physics={})
    refresh_sections()
    notify(tr("%d paramètres trouvés dans le code") % len(code_parameters()), "success")


# --------------------------------------------------------------------------
# build and run
# --------------------------------------------------------------------------

driver = core.Driver()


@ctrl.add("build")
def build(reconfigure=False):
    """Build canoP (after running cmake if reconfigure) and show the build log."""
    ok, msg = driver.start_build(current_settings(), configure=reconfigure, build=True)
    notify(msg, "info" if ok else "error")
    if ok:
        state.log_tab = "build"
        state.main_tab = "logs"
        update_jobs()


@ctrl.add("configure")
def configure():
    """Run cmake only and show the build log."""
    ok, msg = driver.start_build(current_settings(), configure=True, build=False)
    notify(msg, "info" if ok else "error")
    if ok:
        state.log_tab = "build"
        state.main_tab = "logs"
        update_jobs()


@ctrl.add("run")
def run():
    """Launch the editor's ini as a new run of the campaign hors-campagne."""
    canop_campaign.launch_editor_run()


@ctrl.add("stop")
def stop():
    """Stop the active build and run."""
    notify(driver.stop(), "warning")
    update_jobs()


def delete_target(kind):
    """Directory emptied by a delete button: <build>/runs (kind "runs") or the build directory."""
    settings = current_settings()
    if kind == "runs":
        return os.path.join(settings.build, "runs")
    return settings.build


@ctrl.add("ask_delete")
def ask_delete(kind):
    """Open the dialog that confirms emptying a directory."""
    state.delete_kind = kind
    state.delete_path = delete_target(kind)
    state.delete_dialog = True


@ctrl.add("confirm_delete")
def confirm_delete():
    """Empty the directory confirmed in the dialog, unless a build or run is active."""
    state.delete_dialog = False
    kind = state.delete_kind
    if driver.busy("build") or driver.busy("run"):
        notify(tr("Une compilation ou un run est en cours : arrêtez-le d'abord."), "error")
        return
    settings = current_settings()
    path = delete_target(kind)
    if kind == "build" and os.path.isdir(path) and os.listdir(path) and not any(
            os.path.exists(os.path.join(path, f)) for f in ("CMakeCache.txt", core.BUILD_LOG, "runs")):
        notify(tr("Refusé : %s ne ressemble pas à un répertoire de build canoP.") % path, "error")
        return
    ok, msg = core.clear_directory(path, settings.source)
    notify(msg, "success" if ok else "error")
    results.forget()
    state.has_data = False
    state.time_values = []
    if kind == "build":
        driver.jobs.pop("build", None)
        state.executable = settings.executable() or ""
    driver.jobs.pop("run", None)
    update_jobs()


_ports = {}  # ports in use, kept by restart_studio


@ctrl.add("restart_studio")
def restart_studio():
    """Restart the server in place (same process id, ports and address) to load the current code.

    The page reloads itself when the server is back. Builds and runs already started keep going.
    """
    notify(tr("Mise à jour du studio, la page va se recharger…"), "info")

    def _exec():
        sys.stdout.flush()
        sys.stderr.flush()
        # keep the same ports (hence the same address), whatever the port file says
        args = list(sys.argv[1:])
        for flag, value in (("--port", _ports.get("port")), ("--mcp-port", _ports.get("mcp"))):
            if value and not any(a == flag or a.startswith(flag + "=") for a in args):
                args += [flag, str(value)]
        os.execv(sys.executable, [sys.executable, os.path.abspath(sys.argv[0])] + args)

    asyncio.get_event_loop().call_later(0.5, _exec)


def read_tail(path, max_bytes=60000):
    """Last `max_bytes` of a text file, from a line start, or "" if it cannot be read."""
    try:
        with open(path, "rb") as fd:
            fd.seek(0, os.SEEK_END)
            size = fd.tell()
            fd.seek(max(0, size - max_bytes))
            data = fd.read().decode(errors="replace")
    except OSError:
        return ""
    if size > max_bytes:
        data = "…\n" + data.split("\n", 1)[-1]
    return data


_previous_states = {}


def update_jobs():
    """Update the states of the build and run jobs, and notify when one ends."""
    for kind in ("build", "run"):
        job = driver.jobs.get(kind)
        if job is None:
            state[kind + "_state"] = ""
            continue
        st = job.state
        state[kind + "_state"] = st
        state[kind + "_log_path"] = job.log
        before = _previous_states.get(kind)
        if before in ("running", "pending") and st not in ("running", "pending"):
            text = tr("Compilation : %s") if kind == "build" else tr("Simulation : %s")
            colors = {"finished": "success", "cancelled": "warning"}
            notify(text % st, colors.get(st, "error"))  # st: state of the job, not translated
            if kind == "build":
                state.executable = current_settings().executable() or ""
            elif state.follow:
                load_results(go_last=True, quiet=True)
        _previous_states[kind] = st
    state.busy = driver.busy("build") or driver.busy("run")


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------


class Results:
    """Reader of the <prefix>_main.xmf of the run shown, giving the datasets of its time steps."""

    def __init__(self):
        self.forget()

    def forget(self):
        """Drop the reader and the cached dataset."""
        self.path = None
        self.mtime = None
        self.reader = None
        self.times = []
        self.data = None
        self.data_key = None

    def find(self):
        """Path of the main xmf of the run shown, or None."""
        name, text = viewed_run_ini()
        kind, files = core.result_files(viewed_run_dir(), text, name)
        return files[0] if kind == "xdmf" else None

    def refresh(self):
        """Open the main xmf, or reopen it if it changed; return True if it was (re)opened."""
        path = self.find()
        if path is None:
            return False
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return False
        if path == self.path and mtime == self.mtime:
            return False
        reader = vtkXdmfReader()
        reader.SetFileName(path)
        reader.UpdateInformation()
        info = reader.GetOutputInformation(0)
        key = vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        times = list(info.Get(key)) if info.Has(key) else [0.0]
        if not times:
            return False
        self.path, self.mtime, self.reader, self.times = path, mtime, reader, times
        self.data = None
        self.data_key = None
        return True

    def dataset(self, index):
        """Dataset of time step `index` with the derived fields, cached.

        The blocks of a composite output are merged and the cells outside the domain (is_outside)
        are removed.
        """
        index = min(max(int(index), 0), len(self.times) - 1)
        key = (self.path, self.mtime, index)
        if self.data_key == key:
            return self.data
        self.reader.UpdateTimeStep(self.times[index])
        out = self.reader.GetOutputDataObject(0)
        if out is None:
            return None
        if out.IsA("vtkCompositeDataSet"):
            merge = vtkMergeBlocks()
            merge.SetInputData(out)
            merge.Update()
            out = merge.GetOutput()
        data = out.NewInstance()
        data.ShallowCopy(out)
        if data.GetCellData().GetArray("is_outside") is not None:
            data = threshold(data, "is_outside", 0, 0)
        add_derived_fields(data)
        self.data, self.data_key = data, key
        return data


def threshold(data, name, lo, hi):
    """Cells of `data` whose cell field `name` is in [lo, hi]."""
    f = vtkThreshold()
    f.SetInputData(data)
    f.SetInputArrayToProcess(0, 0, 0, 1, name)  # cell data
    f.SetLowerThreshold(lo)
    f.SetUpperThreshold(hi)
    f.SetThresholdFunction(vtkThreshold.THRESHOLD_BETWEEN)
    f.Update()
    out = f.GetOutput().NewInstance()
    out.ShallowCopy(f.GetOutput())
    return out


def add_derived_fields(data):
    """Add the fields of canop_fields.derived_fields to the cell data (see reload_fields)."""
    cd = data.GetCellData()
    fields = {}
    for i in range(cd.GetNumberOfArrays()):
        arr = cd.GetArray(i)
        if arr is not None and arr.GetName() and arr.GetNumberOfComponents() == 1:
            fields[arr.GetName()] = vtk_to_numpy(arr).astype(float)
    try:
        new = canop_fields.derived_fields(fields) or {}
    except Exception as err:  # error in canop_fields.py: report it, keep the output fields
        _fields_module["error"] = "%s: %s" % (type(err).__name__, err)
        return
    n = data.GetNumberOfCells()
    for name, values in new.items():
        values = np.asarray(values, dtype=float)
        if values.shape != (n,):
            continue
        arr = numpy_to_vtk(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), deep=1)
        arr.SetName(str(name))
        cd.AddArray(arr)


results = Results()

_fields_module = {"mtime": None, "error": None}
_view_module = {"mtime": None, "keys": set()}
_campaign_module = {"mtime": None}
_journal_module = {"mtime": None}
_analysis_module = {"mtime": None}


def setup_view_module():
    """Bind canop_view to this module and give its state keys a default and a change handler.

    A change of an overlay key recomputes the overlays and saves the view of the run.
    """
    canop_view.bind(sys.modules[__name__])
    for key, value in canop_view.DEFAULTS.items():
        if key not in state:
            state[key] = value
    new = [k for k in set(canop_view.REDRAW_KEYS) | set(canop_view.SAVED_KEYS) if k not in _view_module["keys"]]
    if new:
        _view_module["keys"].update(new)
        state.change(*new)(on_overlay_params)


def on_overlay_params(**_):
    """Recompute the overlays after a change of their parameters, and save the view of the run."""
    if results.reader is not None and state.has_data:
        data = results.dataset(state.time_index)
        if data is not None:
            canop_view.update_overlays(data)
    save_run_view()


def _changed(module, record):
    """Whether the file of `module` changed since the last call (its mtime is kept in `record`)."""
    try:
        mtime = os.stat(module.__file__).st_mtime
    except OSError:
        return False
    if record["mtime"] is None:
        record["mtime"] = mtime
        return False
    if mtime == record["mtime"]:
        return False
    record["mtime"] = mtime
    return True


def reload_fields():
    """Reload the modules of the studio edited live when their files change.

    These are canop_fields, canop_view, canop_campaign, canop_journal and canop_analysis. The fields
    are recomputed, the interface is rebuilt and pushed through the open connection, and the view is
    redrawn, without a restart or a reconnection.
    """
    import importlib

    fields_changed = _changed(canop_fields, _fields_module)
    view_changed = _changed(canop_view, _view_module)
    campaign_changed = _changed(canop_campaign, _campaign_module)
    journal_changed = _changed(canop_journal, _journal_module)
    analysis_changed = _changed(canop_analysis, _analysis_module)
    if not (fields_changed or view_changed or campaign_changed or journal_changed or analysis_changed):
        return
    names = []
    try:
        if fields_changed:
            importlib.reload(canop_fields)
            names.append(tr("champs dérivés"))
        if campaign_changed:
            importlib.reload(canop_campaign)
            canop_campaign.bind(sys.modules[__name__])
            names.append(tr("campagne"))
        if view_changed:
            importlib.reload(canop_view)
            setup_view_module()
            names.append(tr("visualisation"))
        if journal_changed:
            importlib.reload(canop_journal)
            canop_journal.bind(sys.modules[__name__])
            names.append(tr("journal"))
        if analysis_changed:
            importlib.reload(canop_analysis)
            canop_analysis.bind(sys.modules[__name__])
            names.append(tr("analyse"))
        if campaign_changed or view_changed or journal_changed or analysis_changed:
            build_ui()
    except Exception as err:
        notify(tr("Rechargement impossible : %s: %s") % (type(err).__name__, err), "error")
        return
    _fields_module["error"] = None
    results.data_key = None  # recompute the derived fields
    if results.reader is not None and state.has_data:
        update_view()
    if _fields_module["error"]:
        notify(tr("Erreur dans canop_fields.py : %s") % _fields_module["error"], "error")
    else:
        notify(tr("Rechargé : %s") % ", ".join(names), "success")


def surface(data):
    """Geometry sent to the browser: the slice of a 3D run in slice mode, else the outer surface."""
    bounds = data.GetBounds()
    is_3d = bounds[5] - bounds[4] > 0
    state.dim = 3 if is_3d else 2
    if is_3d and state.view_mode == "slice":
        axis = {"x": 0, "y": 1, "z": 2}[state.slice_axis]
        lo, hi = bounds[2 * axis], bounds[2 * axis + 1]
        origin = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2]
        origin[axis] = lo + float(state.slice_pos) * (hi - lo)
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
        return cut.GetOutput()
    f = vtkDataSetSurfaceFilter()
    f.SetInputData(data)
    f.Update()
    return f.GetOutput()


def update_view(reset_camera=False):
    """Send the time step shown to the browser: field, edges, overlays and labels."""
    if results.reader is None or not results.times:
        state.has_data = False
        return
    data = results.dataset(state.time_index)
    if data is None:
        return
    cd = data.GetCellData()
    names = [cd.GetArrayName(i) for i in range(cd.GetNumberOfArrays())]
    fields = [n for n in names if n and n not in TECHNICAL_ARRAYS]
    state.fields = fields
    if state.field not in fields:
        state.field = next((f for f in ("m", "rho", "rho_mix") if f in fields), fields[0] if fields else None)
    poly = surface(data)
    field = state.field
    if field and poly.GetCellData().GetArray(field) is not None:
        values = vtk_to_numpy(poly.GetCellData().GetArray(field))
        if values.size:
            lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
            state.data_range = [lo, hi]
            if state.auto_range:
                state.color_range = [lo, hi if hi > lo else lo + 1e-12]
    state.mesh = serialize_mesh(poly, field_to_keep=field)
    if state.show_edges:
        edges = vtkExtractEdges()
        edges.SetInputData(poly)
        edges.Update()
        state.edges = serialize_mesh(edges.GetOutput())
    else:
        state.edges = None
    canop_view.update_overlays(data)
    state.n_cells = data.GetNumberOfCells()
    state.has_data = True
    state.data_file = results.path
    t = results.times[min(int(state.time_index), len(results.times) - 1)]
    state.time_label = "t = %.6g  (%d / %d)" % (t, int(state.time_index) + 1, len(results.times))
    if reset_camera:
        orient_camera(data.GetBounds())


def orient_camera(bounds):
    """Orient the camera, then fit the data once the mesh has reached the browser.

    The camera looks along the slice normal (3D slice), from a corner (3D surface) or along z (2D).
    """
    center = [(bounds[2 * i] + bounds[2 * i + 1]) / 2 for i in range(3)]
    if state.dim == 3 and state.view_mode == "slice":
        axis = "xyz".index(state.slice_axis)
        direction = [0.0, 0.0, 0.0]
        direction[axis] = 1.0
        up = [0.0, 1.0, 0.0] if axis == 2 else [0.0, 0.0, 1.0]
    elif state.dim == 3:
        direction, up = [1.0, -1.0, 0.8], [0.0, 0.0, 1.0]
    else:
        direction, up = [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]
    camera = {
        "focalPoint": center,
        "position": [c + d for c, d in zip(center, direction)],
        "viewUp": up,
    }

    def apply():
        ctrl.view_set_camera(camera)
        ctrl.view_reset_camera()

    asyncio.get_event_loop().call_later(0.5, apply)


# view settings saved with each run (<run dir>/canoP_view.json) and restored
# when its results are opened
VIEW_FILE = "canoP_view.json"
VIEW_KEYS = ("field", "preset", "auto_range", "color_range", "show_edges",
             "view_mode", "slice_axis",
             "slice_pos")
_run_view = {"dir": None, "restoring": False}


def restore_run_view():
    """Restore the view settings saved with the run shown."""
    run_dir = viewed_run_dir()
    _run_view["dir"] = run_dir
    try:
        with open(os.path.join(run_dir, VIEW_FILE), encoding="utf-8") as fd:
            saved = json.load(fd)
    except (OSError, ValueError):
        return
    _run_view["restoring"] = True
    try:
        for key in VIEW_KEYS + tuple(canop_view.SAVED_KEYS):
            if key in saved:
                state[key] = saved[key]
    finally:
        _run_view["restoring"] = False


@state.change(*VIEW_KEYS)
def save_run_view(**_):
    """Save the view settings with the run shown, except while they are restored."""
    run_dir = _run_view["dir"]
    if _run_view["restoring"] or not state.has_data or not run_dir or not os.path.isdir(run_dir):
        return
    view = {key: state[key] for key in VIEW_KEYS + tuple(canop_view.SAVED_KEYS) if key in state}
    try:
        tmp = os.path.join(run_dir, "." + VIEW_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fd:
            json.dump(view, fd, indent=1)
        os.replace(tmp, os.path.join(run_dir, VIEW_FILE))
    except OSError:
        pass


def load_results(go_last=True, reset_camera=False, quiet=False):
    """Load or reload the results of the run shown and update the view.

    go_last shows the last time step; quiet gives no message when there is nothing to show.
    """
    try:
        changed = results.refresh()
    except Exception as err:  # partially written file
        if not quiet:
            notify(tr("Lecture impossible : %s") % err, "error")
        return
    if results.reader is None:
        if not quiet:
            notify(tr("Pas encore de sortie dans %s") % viewed_run_dir(), "warning")
        return
    first = not state.has_data
    if first:
        restore_run_view()
    if changed or first:
        state.time_values = results.times
        if go_last or state.time_index >= len(results.times):
            state.time_index = len(results.times) - 1
        update_view(reset_camera=reset_camera or first)


@ctrl.add("open_results")
def open_results():
    """Open the results of the run shown and switch to the Visualisation tab."""
    results.forget()
    load_results(go_last=True, reset_camera=True)
    if state.has_data:
        state.main_tab = "view"


@state.change("time_index", "field", "slice_pos", "show_edges")
def on_view_params(**_):
    """Redraw when the time step, the field, the slice position or the edges change."""
    if results.reader is not None:
        update_view()


@state.change("view_mode", "slice_axis")
def on_view_orientation(**_):
    """Redraw and orient the camera when the view mode or the slice axis changes."""
    if results.reader is not None:
        update_view(reset_camera=True)


@state.change("auto_range")
def on_auto_range(auto_range, **_):
    """Use the full data range when the automatic range is turned on."""
    if auto_range and state.data_range:
        state.color_range = list(state.data_range)


@ctrl.add("set_range")
def set_range(lo, hi):
    """Set the color range typed in the legend and turn the automatic range off."""
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return
    state.auto_range = False
    state.color_range = [lo, hi]


# --------------------------------------------------------------------------
# periodic updates
# --------------------------------------------------------------------------


async def ticker():
    """Every second: update the jobs, reload edited modules, step `playing`, follow the run."""
    last_results = 0.0
    while True:
        await asyncio.sleep(1.0)
        with state:
            update_jobs()
            reload_fields()
            if state.playing and state.time_values:
                state.time_index = (int(state.time_index) + 1) % len(state.time_values)
            now = time.time()
            if state.follow and now - last_results > 3 and (driver.busy("run") or not state.has_data):
                last_results = now
                if state.ini_text:
                    load_results(go_last=True, quiet=True)


@ctrl.add("on_server_ready")
def start_ticker(**_):
    """Start the ticker, and make SIGUSR1 restart the studio like the update button."""
    asyncio.create_task(ticker())
    # kill -USR1 <pid>: same as the update button
    import signal

    def _on_usr1():
        with state:
            restart_studio()

    asyncio.get_event_loop().add_signal_handler(signal.SIGUSR1, _on_usr1)


# --------------------------------------------------------------------------
# initial state
# --------------------------------------------------------------------------


def language_texts():
    """State values that hold texts of the current language (recomputed when it changes)."""
    return {
        "build_launchers": [{"title": tr("ce nœud (direct)"), "value": "direct"},
                            {"title": tr("un nœud de calcul (job Slurm, sbatch)"), "value": "sbatch"}],
        **kokkos_texts(),  # menus of the Kokkos architectures, Slurm partitions
    }


def refresh_language():
    """Texts of the state in the language just chosen, in the studio and its modules."""
    state.update(language_texts())
    state.view_run_name = view_run_label(state.view_run)
    for module in (canop_campaign, canop_journal, canop_analysis, canop_view):
        refresh = getattr(module, "refresh_language", None)
        if refresh:
            refresh()


@state.change("s_language")
def on_language(s_language, **_):
    """Another language chosen: the texts of the state and the interface are rebuilt in it."""
    if s_language == i18n.language():
        return
    i18n.set_language(s_language)
    refresh_language()
    save_settings()
    # rebuilt once this update of the page is handled, as the reloads of the view are (canop_view): a
    # rebuild inside the handling of the update did not reach the page that asked for it the first time
    asyncio.get_running_loop().call_soon(_rebuild_ui)


def _rebuild_ui():
    """Rebuild the interface and push it to the open pages."""
    with state:
        build_ui()


def initial_state(source_override=None):
    """Initial state of the page, from the saved settings (source_override: other sources)."""
    saved = load_settings()
    settings = core.Settings.from_dict(saved.get("settings"))
    if saved.get("settings") and "language" not in saved["settings"]:
        settings.language = "fr"  # saved before the choice of the language: the studio was in French
    i18n.set_language(settings.language)
    if source_override:
        settings.source_dir = source_override
    for k, v in settings.to_dict().items():
        state["s_" + k] = v
    _backend_shown["backend"] = settings.kokkos_backend
    state.update(
        {
            "dims": [{"title": "%dD (canoP_%dd)" % (d, d), "value": d} for d in core.DIMS],
            "launchers": core.LAUNCHERS,
            "gpu_requests": list(core.GPU_REQUESTS),
            "kokkos_backends": ["OpenMP"], "kokkos_arch_host_items": [], "kokkos_arch_gpu_items": {},
            "slurm_partitions": [], "build_dir_resolved": "", "kokkos_is_gpu": False,
            "examples": core.example_inis(settings.source),
            **language_texts(),
            "example_choice": None,
            "ini_path": "",  # the editor starts empty: load an example, an ini or a run of a campaign
            "ini_text": "",
            "ini_saved": "",
            "ini_dirty": False,
            "ini_sections": [],
            "ini_unknown": 0,
            "ini_filter": "",
            "show_defaults": False,
            "code_sections": [],
            "code_keys": {},
            "new_section": None,
            "new_key": "",
            "new_value": "",
            "executable": settings.executable() or "",
            "run_dir_resolved": "",
            "build_state": "",
            "run_state": "",
            "build_log": "",
            "run_log": "",
            "build_log_path": "",
            "run_log_path": "",
            "busy": False,
            "log_tab": "run",
            "main_tab": "campaign",
            "msg_show": False,
            "delete_dialog": False,
            "view_run": "",
            "view_run_path": "",
            "view_run_name": "",
            "delete_kind": "",
            "delete_path": "",
            "msg_text": "",
            "msg_color": "info",
            # view
            "has_data": False,
            "mesh": None,
            "edges": None,
            "fields": [],
            "field": None,
            "presets": list(PRESETS),
            "preset": "Cool to Warm",
            "preset_css": PRESETS,
            "color_range": [0, 1],
            "data_range": [0, 1],
            "auto_range": True,
            "show_edges": False,
            "time_values": [],
            "time_index": 0,
            "time_label": "",
            "playing": False,
            "follow": True,
            "dim": 2,
            "view_mode": "slice",
            "slice_axis": "z",
            "slice_pos": 0.5,
            "n_cells": 0,
            "interactor_2d": INTERACTOR_2D,
            "interactor_3d": INTERACTOR_3D,
            "data_file": "",
        }
    )


# --------------------------------------------------------------------------
# user interface
# --------------------------------------------------------------------------

STATE_COLORS = "{running: 'blue', pending: 'grey', finished: 'green', failed: 'red', cancelled: 'orange'}"
INTERACTOR_2D = [
    {"button": 1, "action": "Pan"},
    {"button": 2, "action": "Pan"},
    {"button": 3, "action": "Zoom", "scrollEnabled": True},
    {"button": 1, "action": "Zoom", "control": True},
]
INTERACTOR_3D = [
    {"button": 1, "action": "Rotate"},
    {"button": 2, "action": "Pan"},
    {"button": 3, "action": "Zoom", "scrollEnabled": True},
    {"button": 1, "action": "Pan", "shift": True},
    {"button": 1, "action": "Zoom", "control": True},
]
# extra DOM events not declared by the vuetify wrappers
BLUR = {"__events": [("blur", "blur"), ("keyup_enter", "keyup.enter")]}


def settings_panel():
    """Build the settings panel of the drawer: code and build, execution, campaign limits."""
    with v3.VExpansionPanels(multiple=True, v_model=("open_panels", [0, 1]), variant="accordion"):
        with v3.VExpansionPanel(title=tr("Code et compilation")):
            with v3.VExpansionPanelText():
                v3.VTextField(label=tr("Sources canoP"), v_model=("s_source_dir",), density="compact",
                              hide_details=True, classes="mb-2")
                v3.VTextField(label=tr("Répertoire de build"), v_model=("s_build_dir",), density="compact",
                              placeholder="<sources>/_build", persistent_placeholder=True,
                              hide_details=True, classes="mb-2")
                v3.VSelect(label=tr("Dimension (exécutable)"), v_model=("s_dim",), items=("dims",),
                           density="compact", hide_details=True, classes="mb-2")
                html.Div(tr("Le modèle de la physique (physics/&lt;modèle&gt;/, en Python avec pykokkos) se choisit "
                            "dans l'ini : simulation.model."), classes="text-caption mb-2")
                v3.VSelect(label=tr("Backend Kokkos"), v_model=("s_kokkos_backend",), items=("kokkos_backends",),
                           density="compact", hide_details=True, classes="mb-2")
                v3.VAutocomplete(label=tr("Architecture CPU (Kokkos_ARCH)"), v_model=("s_kokkos_arch_host",),
                                 items=("kokkos_arch_host_items",), density="compact", hide_details=True,
                                 classes="mb-2", v_if="kokkos_arch_host_items.length > 1")
                v3.VAutocomplete(label=tr("Architecture GPU (Kokkos_ARCH)"), v_model=("s_kokkos_arch_gpu",),
                                 items=("kokkos_arch_gpu_items[s_kokkos_backend] || []",), density="compact",
                                 hide_details=True, classes="mb-2",
                                 v_if="kokkos_is_gpu && (kokkos_arch_gpu_items[s_kokkos_backend] || []).length > 1")
                html.Div(tr("Kokkos (partagé) et pykokkos sont construits avec canoP pour ce backend et ces "
                            "architectures (GPU : celle du GPU des runs, ex. AMPERE80 pour un A100). L'environnement, "
                            "les options CMake et les options Slurm des runs sont propres à chaque backend : ils "
                            "changent avec lui."), classes="text-caption mb-2")
                html.Div(tr("Build de cette variante : {{ build_dir_resolved }}"), classes="text-caption mb-2",
                         style="word-break: break-all")
                # labels with the backend: a template of the current language, %s replaced in the page
                v3.VTextarea(label=("%s.replace('%%s', s_kokkos_backend)" % tr_js("Environnement %s (modules…)"),),
                             v_model=("s_env_setup",), rows=5, density="compact", hide_details=True,
                             classes="mb-2 mono")
                v3.VTextarea(label=("%s.replace('%%s', s_kokkos_backend)" % tr_js("Options CMake %s"),),
                             v_model=("s_cmake_options",), rows=3, auto_grow=True, density="compact",
                             hide_details=True, classes="mb-2 mono")
                html.Div(tr("Le backend et les architectures de Kokkos viennent des menus ci-dessus : le studio "
                            "retire -DKALYPSSO_CORE_KOKKOS_BACKEND, -DKokkos_ARCH_… et -DKALYPSSO_CORE_KOKKOS_BUILD "
                            "de ces options."), classes="text-caption mb-2")
                v3.VTextField(label=tr("Jobs de compilation"), v_model=("s_build_jobs",), type="number",
                              density="compact", hide_details=True, classes="mb-2",
                              title=tr("sur un nœud de calcul : les cœurs demandés (--cpus-per-task)"))
                v3.VSelect(label=tr("Compiler sur"), v_model=("s_build_launcher",), items=("build_launchers",),
                           density="compact", hide_details=True, classes="mb-2")
                v3.VTextarea(label=tr("Options Slurm de la compilation (#SBATCH)"), v_model=("s_build_slurm_options",),
                             rows=2, auto_grow=True, density="compact", hide_details=True, classes="mb-2 mono",
                             v_show="s_build_launcher === 'sbatch'")
                html.Div(tr("Un job d'une tâche avec « Jobs de compilation » cœurs ; "
                            "Cuda et HIP se compilent sans GPU."),
                         classes="text-caption mb-2", v_show="s_build_launcher === 'sbatch'")
                with html.Div(classes="d-flex ga-2"):
                    v3.VBtn(tr("Configurer"), click=ctrl.configure, variant="tonal", size="small",
                            disabled=("['running', 'pending'].includes(build_state)",))
                    v3.VBtn(tr("Compiler"), click=ctrl.build, color="primary", size="small",
                            prepend_icon="mdi-hammer-wrench",
                            disabled=("['running', 'pending'].includes(build_state)",))
                html.Div(tr("{{ executable ? 'Exécutable : ' + executable : 'Exécutable non compilé' }}"),
                         classes="text-caption mt-2", style="word-break: break-all")
                v3.VBtn(tr("Vider le répertoire de build"), click=(ctrl.ask_delete, "['build']"),
                        prepend_icon="mdi-delete-sweep", color="error", variant="tonal", size="small",
                        classes="mt-3", disabled=("busy",))
        with v3.VExpansionPanel(title=tr("Exécution")):
            with v3.VExpansionPanelText():
                v3.VSelect(label=tr("Lanceur"), v_model=("s_launcher",), items=("launchers",), density="compact",
                           hide_details=True, classes="mb-2")
                with html.Div(classes="d-flex ga-2 mb-2"):
                    v3.VTextField(label=tr("Processus MPI"), v_model=("s_nprocs",), type="number",
                                  density="compact", hide_details=True)
                    v3.VTextField(label=tr("Threads OpenMP"), v_model=("s_omp_threads",), type="number",
                                  density="compact", hide_details=True, hint=tr("0 : non défini"))
                with html.Div(classes="d-flex ga-2 mb-2", v_if="kokkos_is_gpu"):
                    v3.VTextField(label=tr("GPU par processus"), v_model=("s_gpus_per_task",), type="number",
                                  density="compact", hide_details=True,
                                  title=tr("avec --gres ou --gpus-per-node : GPU par nœud"))
                    v3.VSelect(label=tr("Demande Slurm"), v_model=("s_gpu_request",), items=("gpu_requests",),
                               density="compact", hide_details=True)
                v3.VTextField(label=tr("Arguments supplémentaires"), v_model=("s_extra_args",), density="compact",
                              hide_details=True, classes="mb-2")
                v3.VTextarea(label=("%s.replace('%%s', s_kokkos_backend)"
                                    % tr_js("Options Slurm des runs %s (#SBATCH)"),),
                             v_model=("s_slurm_options",), rows=4,
                             density="compact", hide_details=True, classes="mono",
                             v_show="s_launcher === 'sbatch'")
                html.Div(tr("Partitions de ce cluster (* : par défaut) :\n{{ slurm_partitions.join('\\n') }}"),
                         v_if="slurm_partitions.length", classes="text-caption mt-1",
                         style="white-space: pre-line", v_show="s_launcher === 'sbatch'")
                html.Div(tr("Garde-fous des campagnes lancées par un agent"), classes="text-subtitle-2 mt-4")
                html.Div(tr("Au-delà, l'agent doit demander votre accord. Ces valeurs ne sont modifiables que "
                            "par vous."), classes="text-caption text-medium-emphasis mb-2")
                with html.Div(classes="d-flex ga-2 mb-2"):
                    v3.VTextField(label=tr("Runs par soumission"), v_model=("s_camp_max_submit",), type="number",
                                  density="compact", hide_details=True)
                    v3.VTextField(label=tr("Runs par campagne"), v_model=("s_camp_max_runs",), type="number",
                                  density="compact", hide_details=True)
                with html.Div(classes="d-flex ga-2 mb-2"):
                    v3.VTextField(label=tr("Nœuds par run"), v_model=("s_camp_max_nodes",), type="number",
                                  density="compact", hide_details=True)
                    v3.VTextField(label=tr("Cœurs par run"), v_model=("s_camp_max_cores",), type="number",
                                  density="compact", hide_details=True,
                                  title=tr("processus MPI x threads OpenMP"))
                v3.VTextField(label=tr("Heures-cœur par soumission"), v_model=("s_camp_max_core_hours",),
                              type="number", density="compact", hide_details=True, classes="mb-2",
                              title=tr("somme sur les runs soumis de cœurs x durée Slurm demandée"))
                with html.Div(classes="d-flex ga-2"):
                    v3.VTextField(label=tr("GPU par run"), v_model=("s_camp_max_gpus",), type="number",
                                  density="compact", hide_details=True)
                    v3.VTextField(label=tr("Heures-GPU par soumission"), v_model=("s_camp_max_gpu_hours",),
                                  type="number", density="compact", hide_details=True)


def params_tab():
    """Build the Run tab: header of the run, structured editor and text of the ini."""
    with v3.VContainer(fluid=True, classes="pa-3"):
        with html.Div(classes="mb-2"):
            canop_campaign.run_header()  # launch / stop, examples, ini of the run (hot-reloaded)
        with v3.VRow(dense=True, align="center", classes="mt-1"):
            with v3.VCol(cols=12, md=4):
                v3.VTextField(label=tr("Filtrer les paramètres"), v_model=("ini_filter",), density="compact",
                              prepend_inner_icon="mdi-magnify", clearable=True, hide_details=True)
            with v3.VCol(cols="auto"):
                v3.VSwitch(label=tr("Afficher les défauts du code"), v_model=("show_defaults",),
                           density="compact", hide_details=True, color="primary")
            with v3.VCol(cols="auto"):
                v3.VChip(tr("{{ ini_unknown }} clé(s) inconnue(s) du code"), v_show="ini_unknown > 0",
                         color="error", size="small", prepend_icon="mdi-alert")
            with v3.VCol(cols="auto"):
                v3.VBtn(tr("Rescanner le code"), click=ctrl.rescan_code, size="small", variant="text",
                        prepend_icon="mdi-refresh")
        with v3.VRow(classes="mt-2"):
            with v3.VCol(cols=12, md=7):
                structured_editor()
            with v3.VCol(cols=12, md=5):
                v3.VTextarea(
                    label=tr("Texte du fichier ini"),
                    model_value=("ini_text",),
                    rows=32,
                    classes="mono",
                    variant="outlined",
                    hint=tr("Modifications prises en compte en quittant le champ"),
                    persistent_hint=True,
                    **{"__events": [("blur", "blur")]},
                    blur="ini_text = $event.target.value",
                )


def structured_editor():
    """Build the structured editor of the ini: one panel per section, and a form to add a key."""
    v3.VAlert(tr("Chargez un fichier ini ou choisissez un exemple."), v_if="!ini_text", type="info",
              variant="tonal", density="compact")
    with v3.VExpansionPanels(multiple=True, v_model=("open_sections", []), v_if="ini_text"):
        with v3.VExpansionPanel(
            v_for="sec in ini_sections",
            key="sec.name",
            value=("sec.name",),
            v_show=("!ini_filter || sec.name.includes(ini_filter.toLowerCase()) "
                    "|| sec.keys.some(k => k.key.includes(ini_filter.toLowerCase()))",),
        ):
            with v3.VExpansionPanelTitle():
                html.Span("[{{ sec.name }}]", classes="font-weight-bold mono")
                html.Span(tr("{{ sec.keys.filter(k => k.set).length }} paramètre(s)"),
                          classes="text-caption ml-3 text-medium-emphasis")
                v3.VIcon("mdi-alert", color="error", size="small", classes="ml-2",
                         v_if="sec.keys.some(k => k.status.startsWith('UNKNOWN'))")
            with v3.VExpansionPanelText():
                with v3.VTable(density="compact"):
                    with html.Tbody():
                        with html.Tr(
                            v_for="item in sec.keys",
                            key="item.key",
                            v_show=("(item.set || show_defaults) && (!ini_filter || sec.name.includes("
                                    "ini_filter.toLowerCase()) || item.key.includes(ini_filter.toLowerCase()))",),
                        ):
                            with html.Td(style="width: 32%", classes="mono"):
                                html.Span("{{ item.key }}",
                                          classes=("item.set ? '' : 'text-medium-emphasis'",))
                                with v3.VTooltip(activator="parent", location="top", max_width=520):
                                    html.Div("{{ item.description }}", v_if="item.description",
                                             classes="font-weight-medium mb-1")
                                    html.Div(tr("{{ item.value || item.default }} : {{ item.value_doc }}"),
                                             v_if="item.value_doc", classes="font-italic mb-1")
                                    html.Div("{{ item.status }}")
                                    html.Div(tr("type : {{ item.type }}"), v_if="item.type")
                                    html.Div(tr("défaut : {{ item.default }}"), v_if="item.default")
                                    html.Div(tr("valeurs : {{ item.choices }}"), v_if="item.choices")
                                    html.Div("{{ item.files }}", v_if="item.files", classes="text-caption")
                            with html.Td():
                                v3.VTextField(
                                    model_value=("item.value",),
                                    placeholder=("item.default",),
                                    density="compact",
                                    variant="plain",
                                    hide_details=True,
                                    classes="mono",
                                    error=("item.status.startsWith('UNKNOWN')",),
                                    blur=(ctrl.set_param, "[sec.name, item.key, $event.target.value]"),
                                    keyup_enter="$event.target.blur()",
                                    **BLUR,
                                )
                            with html.Td(style="width: 90px", classes="text-right"):
                                v3.VChip("{{ item.type }}", v_if="item.type", size="x-small", variant="outlined")
                                v3.VIcon("mdi-alert", v_if="item.status.startsWith('UNKNOWN')", color="error",
                                         size="small")
                            with html.Td(style="width: 40px"):
                                v3.VBtn(icon="mdi-close", v_if="item.set", size="x-small", variant="text",
                                        click=(ctrl.remove_param, "[sec.name, item.key]"))
    with v3.VCard(variant="outlined", classes="mt-3 pa-2", v_if="ini_text"):
        html.Div(tr("Ajouter un paramètre"), classes="text-subtitle-2 mb-2")
        with html.Div(classes="d-flex ga-2 align-center"):
            v3.VCombobox(label=tr("Section"), v_model=("new_section",), items=("code_sections",),
                         density="compact", hide_details=True, style="max-width: 220px")
            v3.VCombobox(label=tr("Clé"), v_model=("new_key",), items=("code_keys[new_section] || []",),
                         density="compact", hide_details=True, style="max-width: 260px")
            v3.VTextField(label=tr("Valeur (défaut si vide)"), v_model=("new_value",), density="compact",
                          hide_details=True)
            v3.VBtn(icon="mdi-plus", click=ctrl.add_param, size="small", color="primary")


def logs_tab():
    """Build the Journal tab (canop_journal)."""
    canop_journal.logs_tab()


def view_tab():
    """Build the Visualisation tab (canop_view)."""
    canop_view.view_tab()


CSS = """
.mono, .mono textarea, .mono input { font-family: ui-monospace, Menlo, Consolas, monospace !important; font-size: 13px !important; }
.log-box { flex: 1 1 auto; min-height: 0; overflow-y: scroll; display: flex; flex-direction: column-reverse;
           background: #111; scrollbar-width: auto; scrollbar-color: #888 #222; }
.scroll-pane { overflow-y: scroll; scrollbar-color: #888 transparent; }
.journal-box { overflow-y: scroll; background: #111; scrollbar-color: #888 #222; }
.log-box::-webkit-scrollbar { width: 12px; }
.log-box::-webkit-scrollbar-track { background: #222; }
.log-box::-webkit-scrollbar-thumb { background: #888; border-radius: 6px; border: 2px solid #222; }
.log-box::-webkit-scrollbar-thumb:hover { background: #aaa; }
.log-text { color: #ddd; font-size: 12px; padding: 8px; margin: 0; white-space: pre-wrap; word-break: break-all; max-width: 100%; }
.legend { position: absolute; right: 12px; bottom: 12px; opacity: 0.92; }
"""

# reload the page when the server comes back after a restart (update button,
# canop-studio --stop/--open, MCP open_studio): the port and key do not change
RELOAD_WATCHER = """
(function () {
  if (window.__canopReloadWatcher) return;
  window.__canopReloadWatcher = true;
  let upCount = 0;
  function lastReload() { try { return +sessionStorage.getItem('canopReload') || 0; } catch (e) { return 0; } }
  function reload() {
    try { sessionStorage.setItem('canopReload', String(Date.now())); } catch (e) {}
    window.location.reload();
  }
  let busy = false;
  setInterval(async function () {
    // the websocket of the page is still open: the server may only be busy (loading a run...),
    // never reload then
    let connected = false;
    try { connected = !!(window.trame && window.trame.client && window.trame.client.isConnected()); } catch (e) {}
    if (connected) { upCount = 0; return; }
    if (busy) return;
    busy = true;
    let ok = false;
    try {
      const ctl = new AbortController();
      const t = setTimeout(function () { ctl.abort(); }, 5000);
      ok = (await fetch(window.location.href, { method: "HEAD", cache: "no-store", signal: ctl.signal })).ok;
      clearTimeout(t);
    } catch (e) {}
    busy = false;
    if (!ok) { upCount = 0; return; }
    upCount += 1;
    // page not connected (server restarted, or page loaded while it was starting) and the
    // server answers again for a few seconds: reload, at most every 8 s
    if (upCount >= 3 && Date.now() - lastReload() > 8000) reload();
  }, 2000);
})();
"""


def build_ui():
    """Build the whole interface; a rebuild is pushed to the open pages."""
    with SinglePageWithDrawerLayout(server, full_height=True) as layout:
        layout.title.set_text("canoP studio")
        client.Style(CSS)
        client.Script(RELOAD_WATCHER)
        layout.toolbar.density = "compact"  # top line: title on the left, messages on the right
        with layout.toolbar:
            v3.VSpacer()
            v3.VChip(tr("compilation : {{ build_state }}"), v_show="['running', 'pending'].includes(build_state)",
                     size="small",
                     color="primary", variant="flat", classes="mr-2")
            v3.VChip(tr("run affiché : {{ view_run_name }}"), v_if="view_run", size="small", color="primary",
                     variant="tonal", classes="mr-3", prepend_icon="mdi-eye")
            # language of the studio (canop_i18n), saved in the settings
            with v3.VBtnToggle(v_model=("s_language",), mandatory=True, density="compact", variant="outlined",
                               divided=True, classes="mr-3", style="height: 28px"):
                v3.VBtn("FR", value="fr", size="small")
                v3.VBtn("EN", value="en", size="small")
        with layout.drawer as drawer:
            drawer.width = 380
            settings_panel()
        with layout.content:
            # 48 px for the top bar, 20 px for the footer of the layout, 38 px for the tabs and their border
            with html.Div(classes="d-flex flex-column", style="height: calc(100vh - 68px)"):
                with v3.VTabs(v_model=("main_tab",), density="compact", classes="border-b", style="flex: none"):
                    v3.VTab(tr("Campagne"), value="campaign", prepend_icon="mdi-chart-scatter-plot")
                    v3.VTab(tr("Run"), value="params", prepend_icon="mdi-file-cog")
                    v3.VTab(tr("Journal"), value="logs", prepend_icon="mdi-text-box-outline")
                    v3.VTab(tr("Visualisation"), value="view", prepend_icon="mdi-cube-outline")
                    v3.VTab(tr("Analyse"), value="analysis", prepend_icon="mdi-chart-line")
                with v3.VWindow(v_model=("main_tab",), classes="flex-grow-1", style="overflow: hidden; min-height: 0"):
                    # same order as the tabs, so that the slide goes the same way
                    with v3.VWindowItem(value="campaign", style="height: calc(100vh - 106px)"):
                        canop_campaign.campaign_tab()
                    with v3.VWindowItem(value="params", classes="scroll-pane",
                                        style="height: calc(100vh - 106px)"):
                        params_tab()
                    with v3.VWindowItem(value="logs", style="height: calc(100vh - 106px)"):
                        logs_tab()
                    with v3.VWindowItem(value="view", style="height: calc(100vh - 106px)", eager=True):
                        view_tab()
                    with v3.VWindowItem(value="analysis", style="height: calc(100vh - 106px)"):
                        canop_analysis.analysis_tab()
        with v3.VDialog(v_model=("delete_dialog",), max_width=520):
            with v3.VCard():
                v3.VCardTitle(tr("{{ delete_kind === 'build' ? 'Vider le répertoire de build ?' "
                                 ": 'Supprimer tous les runs ?' }}"))
                with v3.VCardText():
                    html.Div(tr("Tout le contenu de ce répertoire sera supprimé définitivement :"))
                    html.Div("{{ delete_path }}", classes="mono my-2", style="word-break: break-all")
                    html.Div(tr("Il faudra tout recompiler (configuration CMake comprise)."),
                             v_if="delete_kind === 'build'", classes="text-caption")
                with v3.VCardActions():
                    v3.VSpacer()
                    v3.VBtn(tr("Annuler"), click="delete_dialog = false", variant="text")
                    v3.VBtn(tr("Supprimer"), click=ctrl.confirm_delete, color="error", variant="flat")
        v3.VSnackbar("{{ msg_text }}", v_model=("msg_show",), color=("msg_color",), timeout=6000,
                     location="bottom right", multi_line=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def code_server_proxy():
    """URL pattern of the code-server port proxy ('.../proxy/{{port}}/'), or None.

    None when no code-server of this user runs on this node: its proxy only reaches ports of the node
    it runs on. The server of VS Code Remote-SSH (~/.vscode-server/.../bin/code-server) is not one: it
    has no proxy, and VS Code forwards the port of the studio instead.
    """
    bind = None
    found = False
    # a running code-server of this user, given --bind-addr on its command line
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit():
            continue
        try:
            if os.stat("/proc/" + pid).st_uid != os.getuid():
                continue
            with open("/proc/%s/cmdline" % pid, "rb") as fd:
                argv = fd.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if not any("code-server" in a for a in argv[:2]) or any(vscode_server_program(a) for a in argv[:2]):
            continue
        found = True
        for i, a in enumerate(argv):
            if a == "--bind-addr" and i + 1 < len(argv):
                bind = argv[i + 1]
            elif a.startswith("--bind-addr="):
                bind = a.split("=", 1)[1]
        if bind:
            break
    if not found:
        return None
    # the address of code-server as the browser sees it, given by code-server to its terminals
    uri = os.environ.get("VSCODE_PROXY_URI", "")
    if "{{port}}" in uri and uri.startswith("http"):
        return uri
    if not bind:
        return None
    return "http://%s/proxy/{{port}}/" % bind


def persistent_secret(path):
    """Random secret kept in `path` (mode 600), created when missing or readable by others."""
    try:
        if os.stat(path).st_mode & 0o077 == 0:
            with open(path, encoding="utf-8") as fd:
                key = fd.read().strip()
            if len(key) >= 24:
                return key
    except OSError:
        pass
    key = secrets.token_urlsafe(24)
    if os.path.exists(path):
        os.remove(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(key)
    return key


def port_is_free(host, port):
    """Whether `port` can be bound on `host`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # as the server does: connections of a previous run in TIME_WAIT do not hold the port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1" if host == "localhost" else host, port))
        except OSError:
            return False
    return True


def write_endpoint(port, mcp_port, query, proxy):
    """Record where this studio runs, for the MCP bridge of Claude Code (canop_mcp_bridge.py).

    The file is removed at exit. There is one file per node, since the home directory is shared.
    """
    import atexit

    path = os.path.join(CONFIG_DIR, "studio-%s.json" % socket.gethostname())
    info = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "port": port,
        "mcp_port": mcp_port,
        "url_direct": "http://localhost:%d/%s" % (port, query),
        "url_code_server": proxy.replace("{{port}}", str(port)) + query if proxy else None,
        "log": os.environ.get("CANOP_STUDIO_LOG"),
    }
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(info, out)

    def _remove():
        try:
            with open(path, encoding="utf-8") as fd:
                if json.load(fd).get("pid") == os.getpid():
                    os.remove(path)
        except (OSError, ValueError):
            pass

    atexit.register(_remove)


def main():
    """Parse the command line, set up the studio and its MCP server, and start the trame server."""
    server.cli.add_argument("--canop-source", help="canoP source directory (default: this repository)")
    server.cli.add_argument("--mcp-port", type=int, default=0,
                            help="port of the MCP server (default: first free port from 8190)")
    server.cli.add_argument("--no-mcp", "--no-assistant", dest="no_mcp", action="store_true",
                            help="disable the MCP server")
    args, _ = server.cli.parse_known_args()

    # websocket protected by a random key, readable by the user only; kept
    # across starts so that the address stays the same (delete the file to
    # get a new one)
    os.makedirs(CONFIG_DIR, mode=0o700, exist_ok=True)
    key_file = os.path.join(CONFIG_DIR, "auth_key")
    key = persistent_secret(key_file)
    if "--authKeyFile" not in sys.argv:
        sys.argv += ["--authKeyFile", key_file]

    vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_ERROR)
    initial_state(args.canop_source)
    mcp_port = 0
    if not args.no_mcp:
        global assistant
        try:
            import canop_assistant
        except ImportError as err:
            print("canop-studio: MCP server disabled (%s); run canop-studio --setup" % err)
        else:
            mcp_port = args.mcp_port or next((p for p in range(8190, 8300) if port_is_free("localhost", p)), 0)
            if args.mcp_port and not port_is_free("localhost", mcp_port):
                sys.exit(tr("canop-studio: le port MCP %d est déjà utilisé") % mcp_port)
            if mcp_port:
                assistant = canop_assistant
                assistant.install(sys.modules[__name__], mcp_port)
    refresh_sections()
    kokkos_choices(current_settings().source)
    state.build_dir_resolved = current_settings().build
    state.kokkos_is_gpu = current_settings().gpu
    setup_view_module()
    canop_campaign.bind(sys.modules[__name__])
    canop_journal.bind(sys.modules[__name__])
    canop_analysis.bind(sys.modules[__name__])
    build_ui()

    host = args.host if args.host else "localhost"
    explicit = any(a in ("-p", "--port") or a.startswith("--port=") for a in sys.argv[1:])
    if explicit:
        port = int(args.port)
        if not port_is_free(host, port):
            sys.exit(tr("canop-studio: le port %d est déjà utilisé, choisissez-en un autre avec --port") % port)
    else:
        # the port of the previous start first, so that the address stays the same
        port_file = os.path.join(CONFIG_DIR, "port-%s" % socket.gethostname())
        try:
            with open(port_file, encoding="utf-8") as fd:
                last = [int(fd.read().strip())]
        except (OSError, ValueError):
            last = []
        port = next((p for p in last + list(range(8090, 8200)) if port_is_free(host, p)), 0)
        if not port:
            sys.exit(tr("canop-studio: aucun port libre entre 8090 et 8199, utilisez --port"))
        with open(port_file, "w", encoding="utf-8") as out:
            out.write(str(port))

    _ports.update(port=port, mcp=mcp_port)
    query = "index.html?secret=%s" % key
    print(tr("\n  canoP studio, ouvrez dans votre navigateur :\n"))
    proxy = code_server_proxy()
    if proxy:
        print(tr("    via code-server : %s%s") % (proxy.replace("{{port}}", str(port)), query))
        print(tr("    (même adresse de base que celle où vous ouvrez code-server)\n"))
    elif os.path.exists(os.path.expanduser("~/.config/code-server")):
        print(tr("    (pas de code-server sur ce nœud, %s : pour passer par code-server,\n"
                 "     lancez canop-studio depuis un terminal de code-server, sur son nœud)\n") % socket.gethostname())
    print(tr("    en direct       : http://localhost:%d/%s") % (port, query))
    print(tr("    (tunnel ssh : ssh -L %d:localhost:%d %s)\n") % (port, port, socket.gethostname()))
    print(tr("  La clé est gardée dans %s (supprimez-le pour en changer).") % key_file)
    print(tr("  Ctrl-C pour arrêter le serveur.\n"))
    if assistant:
        print(tr("  Serveur MCP : http://127.0.0.1:%d/mcp  (jeton dans %s)")
              % (mcp_port, os.path.join(CONFIG_DIR, "mcp_token")))
        print(tr("  Claude Code ouvert sur le dépôt canoP le trouve tout seul (.mcp.json)."))
        print(tr("  Ailleurs, une fois, sur ce nœud :\n"))
        print("    " + state.mcp_command + "\n")
        write_endpoint(port, mcp_port, query, proxy)
    sys.stdout.flush()
    # trame stops after 5 minutes without any browser connected by default;
    # keep the server up (runs are long, tabs get closed) unless asked
    timeout = None if any(a.startswith("--timeout") for a in sys.argv[1:]) else 0
    server.start(port=port, host=host, open_browser=False, timeout=timeout)


if __name__ == "__main__":
    main()
