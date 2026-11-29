# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Campagne tab of canoP studio: parameter campaigns stored as signac projects.

A campaign is a signac project in <sources>/_campaigns/<name>/ (next to _build, so that emptying
the build keeps it). Its document holds the base ini (that of the editor when the campaign was
made) and the swept parameters. Each job is one run: its state point is {section: {key: value}},
the parameters it changes in the base ini, and its workspace directory is the run directory
(<name>-<id>.ini, outputs, its own view canoP_view.py / canoP_fields.py).

State of a job, from its files and from Slurm:
    préparé      ini written, not submitted
    en file      Slurm job pending
    en cours     Slurm job running
    terminé      <prefix>_main.xmf complete
    interrompu   outputs but no job and no complete main file
    échoué       submitted, no longer in Slurm, no output

The runs made from the Run tab ("Charger dans la campagne") go by default to the campaign
"hors-campagne", which cannot be deleted. Their state point is {"name", "created", "uid"} and their
whole ini is in the job document. Every run of the studio belongs to a campaign.

Run tab: the editor is bound to the run whose ini it shows (its ini_path is in
<campaign>/workspace/<id>/). Editing writes the ini of that run; "Lancer" relaunches it in place,
after removing its previous outputs. Without a bound run (an example in the editor), the ini must
first be loaded into a campaign.

Each campaign is also a signac-flow project: <campaign>/project.py (operations "run" and "metrics")
and templates/script.sh (the sbatch script of the studio), copied from
tools/trame/campaign_template/. The prepared runs are submitted with
"python project.py submit -o run", with the launch settings of the studio written in the project
document ("launch") at each submission; the metrics of the finished runs are computed with
"python project.py run -o metrics". The same commands work without the studio. The Run tab
launches its run directly, with the launcher of the studio ("direct" included). The project can
also be used from Python (signac.get_project(path)) or with signac-flow, by scripts or by an agent.

Each campaign is a git repository with its own physics (physics/, copied from the canoP sources
when the campaign is made). Each launch commits the physics if it changed, writes the commits of
canoP and of the physics at the top of the ini of the run, copies the physics of that commit into
the run (canoP_physics/, read by canoP through CANOP_PHYSICS_DIR) and commits the inis, views and
signac files (section "versioning of a campaign", REPO_README).

The running studio reloads this file as soon as it is saved (the interface is rebuilt through the
open connection).
"""

import asyncio
import dataclasses
import glob
import io
import itertools
import os
import re
import secrets
import shlex
import sys
import shutil
import subprocess
import tarfile
import time

import json

import canop_core as core
import signac
from canop_i18n import tr

app = None  # the canop_app module, set by bind()

OUTSIDE = "hors-campagne"  # default campaign of the runs made from the Run tab

# execution settings that a sweep may vary per run ("launch.nprocs = 1, 2, 4"): in the state point of the
# job, not in its ini; project.py submits each run with them (studio settings for the others)
LAUNCH_KEYS = ("nprocs", "omp_threads", "nodes", "time", "partition", "gpus_per_task")

DEFAULTS = {"camp_names": [], "camp_name": "", "camp_jobs": [], "camp_columns": [], "camp_selected": "",
            "camp_detail": None, "camp_info": None, "camp_new_dialog": False, "camp_new_name": "",
            "camp_new_sweep": "", "camp_new_preview": "", "camp_submit_dialog": False,
            "camp_delete_dialog": False, "camp_stop_dialog": False, "camp_job_delete_dialog": False,
            "camp_outside": OUTSIDE, "camp_import_n": 0, "camp_reset_dialog": False,
            "editor_run": None, "camp_target": OUTSIDE, "run_launch": {}, "run_launch_defaults": {},
            "run_launch_effective": None}

STATES = {"préparé": "grey", "en file": "orange", "en cours": "primary", "terminé": "success",
          "interrompu": "error", "échoué": "error"}


def state_label(state):
    """A run state as shown in the page: the states themselves stay in French (signac data, MCP tools)."""
    return {"préparé": tr("préparé"), "en file": tr("en file"), "en cours": tr("en cours"),
            "terminé": tr("terminé"), "interrompu": tr("interrompu"), "échoué": tr("échoué")}.get(state, state)


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_slurm = {"time": 0.0, "states": {}}


def bind(application):
    """Attach this module to the studio (the canop_app module): controller, state, handlers, watchers."""
    global app
    app = application
    for key, value in DEFAULTS.items():
        if key not in app.state:
            app.state[key] = value
    ctrl = app.ctrl
    ctrl.camp_refresh = refresh
    ctrl.camp_select_job = select_job
    ctrl.camp_show = show
    ctrl.camp_load_ini = load_in_editor
    ctrl.camp_create = create
    ctrl.camp_submit = submit_prepared
    ctrl.camp_delete = delete
    ctrl.camp_stop = stop_campaign
    ctrl.camp_delete_job = delete_job
    ctrl.camp_journal = journal
    ctrl.camp_import = import_build_runs
    ctrl.camp_reset = reset_prepared
    ctrl.run_editor = launch_editor_run
    ctrl.run_ic = generate_initial_condition
    ctrl.ic_back = ic_back
    ctrl.stop_editor = stop_editor_run
    ctrl.add_to_campaign = add_to_campaign
    ensure_outside()
    if not app.state.camp_name:
        app.state.camp_name = OUTSIDE
    if not app.state.view_run:
        latest = latest_run()
        if latest:
            app.state.view_run = latest
    _update_editor_run()
    # register each handler once: they call the current code of this module, even after a reload
    done = app.__dict__.setdefault("_canop_campaign_registered", set())
    if getattr(app, "_canop_campaign_handlers", False):  # handlers registered by an earlier version of this module
        done.update({"camp_name", "new_sweep"})
    handlers = {
        "camp_name": lambda: app.state.change("camp_name")(lambda **kw: _on_camp_name(**kw)),
        "new_sweep": lambda: app.state.change("camp_new_sweep", "camp_new_dialog")(lambda **kw: _on_new_sweep(**kw)),
        "ini_path": lambda: app.state.change("ini_path")(lambda **kw: _update_editor_run()),
        "ini_text": lambda: app.state.change("ini_text")(lambda **kw: _on_editor_text(**kw)),
        "run_launch": lambda: app.state.change("run_launch")(lambda **kw: _on_run_launch(**kw)),
    }
    for key, register in handlers.items():
        if key not in done:
            register()
            done.add(key)
    start_watch()


def refresh_language():
    """Texts of the state in the language just chosen (canop_app.refresh_language).

    They are the table and details of the campaign shown (state labels, column titles, counts, origin of
    the version of canoP), the preview of the sweep of a new campaign and the resources of the run of the
    editor.
    """
    if app is None:
        return
    try:
        refresh()
    except Exception:  # signac or Slurm unavailable: the next refresh translates them
        pass
    _on_new_sweep()
    _, job = editor_job()
    if job is not None:
        app.state.run_launch_effective = _effective_text(job)


# --------------------------------------------------------------------------
# campaigns and jobs
# --------------------------------------------------------------------------


def root():
    """Directory of the campaigns: _campaigns, next to the build directory."""
    return os.path.join(os.path.dirname(app.current_settings().build.rstrip("/")), "_campaigns")


def campaign_names():
    """Names of the campaigns: the directories of root() that hold a signac project."""
    folder = root()
    if not os.path.isdir(folder):
        return []
    return sorted(n for n in os.listdir(folder) if os.path.isdir(os.path.join(folder, n, ".signac")))


def project(name):
    """The signac project of campaign `name`."""
    return signac.get_project(os.path.join(root(), name))


def ensure_outside():
    """Create the campaign hors-campagne if missing (flow files, git repository); return its project."""
    path = os.path.join(root(), OUTSIDE)
    if not os.path.isdir(os.path.join(path, ".signac")):
        os.makedirs(path, exist_ok=True)
        proj = signac.init_project(path)
        proj.doc["kind"] = "outside"
        proj.doc["sweep"] = []
        proj.doc["created"] = time.strftime("%Y-%m-%d %H:%M")
    install_flow(path)
    ensure_repo(path)  # an error is reported at the launch of a run
    return project(OUTSIDE)


FLOW_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "campaign_template")


def install_flow(path):
    """Copy project.py, templates/script.sh and analysis.py into the campaign if missing."""
    for rel in ("project.py", os.path.join("templates", "script.sh"), "analysis.py"):
        dst = os.path.join(path, rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(FLOW_TEMPLATE, rel), dst)


def launch_doc():
    """Launch settings of the studio for project.py, written in the project document at each submission."""
    settings = app.current_settings()
    exe = settings.executable() or ""
    return {"command": app.driver.run_command(settings, exe, "{ini}"), "executable": exe,
            "extra_args": settings.extra_args, "nprocs": settings.nprocs, "omp_threads": settings.omp_threads,
            "env_setup": settings.environment(), "slurm_options": settings.slurm_options, "dim": settings.dim,
            "backend": settings.kokkos_backend, "variant": settings.variant, "gpu": settings.gpu,
            "gpus_per_task": settings.gpus_per_task, "gpu_request": settings.gpu_request,
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}


def _slurm_option(text, *names):
    """Value of a #SBATCH option in the Slurm lines of the studio, or None."""
    for line in (text or "").splitlines():
        m = re.match(r"\s*#SBATCH\s+(--[\w-]+|-\w)(?:[=\s]+(\S+))?", line)
        if m and m.group(1) in names:
            return m.group(2)
    return None


def hours(value):
    """Slurm time (MM, MM:SS, HH:MM:SS, D-HH[:MM[:SS]]) in hours, or None."""
    if value is None:
        return None
    text = str(value).strip()
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
        parts = [int(x) for x in text.split(":")] + [0, 0]
        h, m, sec = parts[0], parts[1], parts[2]
    else:
        parts = [int(x) for x in text.split(":")]
        if len(parts) == 1:
            h, m, sec = 0, parts[0], 0
        elif len(parts) == 2:
            h, m, sec = 0, parts[0], parts[1]
        else:
            h, m, sec = parts[0], parts[1], parts[2]
    return days * 24 + h + m / 60.0 + sec / 3600.0


def own_launch(job):
    """Execution settings of a run: those of its job document over those of its state point.

    The job document ("launch") is set in the Run tab, the state point (launch.*) by the sweep.
    """
    sp = job.sp().get("launch")
    own = dict(sp) if isinstance(sp, dict) else {}
    doc = job.doc.get("launch")
    if doc:
        own.update({k: v for k, v in _plain(doc).items() if v not in (None, "")})
    return own


def resources(job):
    """Resources of a run, from its own execution settings (own_launch), else from those of the studio."""
    settings = app.current_settings()
    own = own_launch(job)
    nodes = own.get("nodes", _slurm_option(settings.slurm_options, "--nodes", "-N") or 1)
    time_ = own.get("time", _slurm_option(settings.slurm_options, "--time", "-t"))
    nprocs = int(own.get("nprocs", settings.nprocs) or 1)
    threads = int(own.get("omp_threads", settings.omp_threads) or 0)
    gpt = int(own.get("gpus_per_task", settings.gpus_per_task) or 1) if settings.gpu else 0
    gpus = (nprocs * gpt if settings.gpu_request == "gpus-per-task" else gpt) if settings.gpu else 0
    return {"nprocs": nprocs, "omp_threads": threads, "cores": nprocs * max(threads, 1), "gpus": gpus,
            "gpus_per_task": gpt,
            "nodes": int(str(nodes).rsplit("-", maxsplit=1)[-1]) if str(nodes).strip() else 1, "time": time_,
            "hours": hours(time_), "partition": own.get("partition") or
            _slurm_option(settings.slurm_options, "--partition", "-p")}


def check_limits(name, job_ids):
    """Messages of the limits of the Execution panel exceeded by submitting these runs."""
    settings = app.current_settings()
    proj = project(name)
    problems, core_hours, gpu_hours, unknown = [], 0.0, 0.0, 0
    for job_id in job_ids:
        r = resources(proj.open_job(id=job_id))
        if r["nodes"] > settings.camp_max_nodes:
            problems.append(tr("run %s : %d nœuds (limite %d)") % (job_id[:8], r["nodes"], settings.camp_max_nodes))
        if r["cores"] > settings.camp_max_cores:
            problems.append(tr("run %s : %d cœurs (limite %d)") % (job_id[:8], r["cores"], settings.camp_max_cores))
        if r["gpus"] > settings.camp_max_gpus:
            problems.append(tr("run %s : %d GPU (limite %d)") % (job_id[:8], r["gpus"], settings.camp_max_gpus))
        if r["hours"] is None:
            unknown += 1
        else:
            core_hours += r["cores"] * r["hours"]
            gpu_hours += r["gpus"] * r["hours"]
    if len(job_ids) > settings.camp_max_submit:
        problems.append(tr("%d runs à soumettre (limite %d)") % (len(job_ids), settings.camp_max_submit))
    if gpu_hours > settings.camp_max_gpu_hours:
        problems.append(tr("%.0f heures-GPU demandées (limite %d)") % (gpu_hours, settings.camp_max_gpu_hours))
    if core_hours > settings.camp_max_core_hours:
        problems.append(tr("%.0f heures-cœur demandées (limite %d)") % (core_hours, settings.camp_max_core_hours))
    if unknown:
        problems.append(tr("%d run(s) sans durée Slurm (--time) : heures-cœur inconnues") % unknown)
    return problems


def flow(name, *args, wait=True):
    """Run "python project.py <args>" in the campaign.

    Return (returncode, output), or the process when wait is False.
    """
    cmd = [sys.executable, "project.py"] + list(args)
    if not wait:
        return subprocess.Popen(cmd, cwd=os.path.join(root(), name), env=core.clean_env(),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    q = subprocess.run(cmd, cwd=os.path.join(root(), name), env=core.clean_env(), capture_output=True, text=True,
                       timeout=600, check=False)
    return q.returncode, (q.stdout + q.stderr)


def latest_run():
    """Directory of the most recent run of all campaigns, or None."""
    best_time, best_path = None, None
    for name in campaign_names():
        ws = os.path.join(root(), name, "workspace")
        if os.path.isdir(ws):
            for entry in os.listdir(ws):
                path = os.path.join(ws, entry)
                t = os.path.getmtime(path)
                if best_time is None or t > best_time:
                    best_time, best_path = t, path
    return best_path


def job_ini_text(proj, job):
    """Ini of a job: that of its job document if any, else the base ini with its parameters."""
    if "ini" in job.doc:
        return job.doc["ini"]
    return ini_for(proj.doc.get("base_ini", ""), job.sp())


def columns_of(proj):
    """Key paths shown as columns: the swept parameters, or name and creation date (hors-campagne)."""
    if proj.doc.get("kind") == "outside":
        return [("name",), ("created",)]
    return [tuple(n) for n, _ in proj.doc.get("sweep", [])]


def sp_value(sp, keys):
    """Value at the key path `keys` of a state point, or ""."""
    value = sp
    for k in keys:
        value = value.get(k, "") if isinstance(value, dict) else ""
    return value


def parse_value(text):
    """Value of a sweep as an int, a float or a string."""
    text = text.strip()
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_sweep(text):
    """Parse 'section.key = v1, v2' lines into [((section, key), [values])]."""
    sweep = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line or "." not in line.split("=", 1)[0]:
            raise ValueError(tr("ligne %d : « section.clé = v1, v2, … » attendu") % n)
        name, values = line.split("=", 1)
        section, key = (s.strip() for s in name.split(".", 1))  # case kept (written as given)
        if section.lower() == "launch":
            section, key = "launch", key.lower()
            if key not in LAUNCH_KEYS:
                raise ValueError(tr("ligne %d : launch.%s inconnu (%s)") % (n, key, ", ".join(LAUNCH_KEYS)))
        vals = [parse_value(v) for v in values.split(",") if v.strip()]
        if not section or not key or not vals:
            raise ValueError(tr("ligne %d : section, clé ou valeurs manquantes") % n)
        sweep.append(((section, key), vals))
    if not sweep:
        raise ValueError(tr("aucun paramètre à faire varier"))
    return sweep


def state_points(sweep):
    """Cartesian product of the sweep, as signac state points {section: {key: value}}."""
    names = [name for name, _ in sweep]
    for combo in itertools.product(*[vals for _, vals in sweep]):
        sp = {}
        for (section, key), value in zip(names, combo):
            sp.setdefault(section, {})[key] = value
        yield sp


def ini_for(base, sp):
    """Base ini with the parameters of a state point; its execution settings (launch.*) stay out."""
    text = base
    for section, keys in sp.items():
        if section == "launch" or not isinstance(keys, dict):  # execution settings, not in the ini
            continue
        for key, value in keys.items():
            text = core.ini_set(text, section, key, repr(value) if isinstance(value, float) else str(value))
    return text


def job_name(campaign, job):
    """Name of a run: <campaign>-<id8>, or <name>-<id8> in hors-campagne."""
    base = job.sp().get("name") if campaign == OUTSIDE else campaign
    return "%s-%s" % (base or campaign, job.id[:8])


def write_job_ini(campaign, proj, job):
    """Write the ini of a run of a sweep in its directory; return its path."""
    path = os.path.join(job.path, job_name(campaign, job) + ".ini")
    with open(path, "w", encoding="utf-8") as fd:
        fd.write(ini_for(proj.doc["base_ini"], job.sp()))
    return path


def _slurm_jobs():
    """Jobs of the user as [(Slurm id, state, name)], cached for 10 s."""
    if time.time() - _slurm["time"] > 10:
        try:
            q = subprocess.run(["squeue", "-h", "--me", "-o", "%i|%T|%j"], env=core.clean_env(),
                               capture_output=True, text=True, timeout=20, check=False)
            if q.returncode == 0:
                _slurm["jobs"] = [tuple(line.split("|", 2)) for line in q.stdout.splitlines() if line.count("|") >= 2]
        except (OSError, subprocess.TimeoutExpired):
            pass
        _slurm["time"] = time.time()
    return _slurm.get("jobs", [])


def _slurm_of(job, job_id_file):
    """Return (Slurm id, state) of a run, found by the id it wrote or by its signac-flow job name."""
    for sid, st, name in _slurm_jobs():
        if (job_id_file and sid == job_id_file) or ("/%s/" % job.id) in name:
            return sid, st
    return "", ""


_TIME_RE = re.compile(rb'<Time[^>]*Value="([^"]+)"')


def _last_time(xmf):
    """Time of an output xmf file, or None."""
    try:
        with open(xmf, "rb") as fd:
            m = _TIME_RE.search(fd.read(4096))
        return float(m.group(1)) if m else None
    except (OSError, ValueError):
        return None


def job_files(campaign, proj, job):
    """Outputs and Slurm id of a job, from its directory."""
    text = job_ini_text(proj, job)
    out_dir = os.path.normpath(os.path.join(job.path, core.ini_get(text, "output", "outputDir", "./") or "./"))
    prefix = core.output_prefix(text, out_dir)
    steps = sorted(glob.glob(os.path.join(glob.escape(out_dir), glob.escape(prefix) + "_iter*.xmf")))
    main = os.path.join(out_dir, prefix + "_main.xmf")
    job_id = ""
    elapsed = None
    try:
        with open(os.path.join(job.path, "canoP_job.id"), encoding="utf-8") as fd:
            job_id = fd.read().strip()
        # canoP_job.id is written when the run starts, canoP.log until it ends
        elapsed = os.path.getmtime(os.path.join(job.path, core.RUN_LOG)) - \
            os.path.getmtime(os.path.join(job.path, "canoP_job.id"))
    except OSError:
        pass
    return {"n_outputs": len(steps), "last_time": _last_time(steps[-1]) if steps else None, "elapsed": elapsed,
            "complete": os.path.isfile(main) and core.xdmf_complete(main), "job_id": job_id,
            "traces": bool(job_id) or os.path.exists(os.path.join(job.path, core.RUN_LOG))}


def jobs_table(name):
    """Return (column titles, rows) of the runs of campaign `name`, with their states."""
    proj = project(name)
    cols = columns_of(proj)
    jobs = list(proj.find_jobs())
    files = {job.id: job_files(name, proj, job) for job in jobs}
    rows = []
    for job in jobs:
        f = files[job.id]
        sid, st = _slurm_of(job, f["job_id"])
        if st == "PENDING":
            state = "en file"
        elif st or job.path == _driver_run_dir():
            state = "en cours"
        elif f["complete"]:
            state = "terminé"
        elif f["n_outputs"]:
            state = "interrompu"
        elif f["job_id"] or "submitted" in job.doc:
            state = "échoué"  # submitted, gone, nothing written: see its canoP.log
        else:
            state = "préparé"
        sp = job.sp()
        rows.append({"id": job.id, "short": job.id[:8], "path": job.path, "state": state, "color": STATES[state],
                     "state_label": state_label(state), "n_outputs": f["n_outputs"], "job_id": sid or f["job_id"],
                     "slurm_id": sid,
                     "metrics": _plain(job.doc.get("metrics")),
                     "elapsed_s": round(f["elapsed"]) if f["elapsed"] is not None and f["elapsed"] >= 0 else None,
                     "t": "%.4g" % f["last_time"] if f["last_time"] is not None else "",
                     "values": [str(sp_value(sp, c)) for c in cols],
                     "running": job.path == _driver_run_dir(), "traces": f["traces"]})
    if proj.doc.get("kind") == "outside":
        rows.sort(key=lambda r: r["values"][1], reverse=True)  # most recent first
    else:
        rows.sort(key=lambda r: r["values"])
    labels = {("name",): "nom", ("created",): "créé le"}
    return [labels.get(c, ".".join(c)) for c in cols], rows


def _plain(value):
    """A signac synced collection as plain JSON data."""
    return value() if callable(value) else value


def _driver_run_dir():
    """Directory of the run launched from the Run tab while it is active, else None."""
    job = app.driver.jobs.get("run")
    return getattr(job, "cwd", None) if job is not None and job.active else None


# --------------------------------------------------------------------------
# actions
# --------------------------------------------------------------------------


def refresh():
    """Update the list of campaigns and the table of the campaign shown."""
    state = app.state
    state.camp_names = campaign_names()
    if state.camp_name and state.camp_name not in state.camp_names:
        state.camp_name = ""
    if not state.camp_name:
        state.camp_jobs, state.camp_columns, state.camp_info, state.camp_detail = [], [], None, None
        return
    try:
        columns, rows = jobs_table(state.camp_name)
    except Exception as err:
        app.notify(tr("Campagne %s : %s: %s") % (state.camp_name, type(err).__name__, err), "error")
        return
    proj = project(state.camp_name)
    install_flow(proj.path)
    _compute_metrics(state.camp_name, rows)
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    # the column titles of hors-campagne are keys of the parameters of its runs (summary): translated here only
    titles = {"nom": tr("nom"), "créé le": tr("créé le")}
    state.camp_columns, state.camp_jobs = [titles.get(c, c) for c in columns], rows
    state.camp_info = {"path": proj.path, "base": proj.doc.get("base_ini_path", ""),
                       "created": proj.doc.get("created", ""), "n": len(rows),
                       "counts": ", ".join("%d %s" % (n, state_label(s)) for s, n in counts.items()),
                       "n_prepared": counts.get("préparé", 0),
                       "n_alive": counts.get("en file", 0) + counts.get("en cours", 0),
                       "outside": proj.doc.get("kind") == "outside", "n_reset": len(reset_names(rows)),
                       "repo": repo_info(proj.path)}
    state.camp_import_n = len(old_build_runs()) if state.camp_name == OUTSIDE else 0
    if state.camp_selected:
        select_job(state.camp_selected)


def _on_camp_name(**_):
    """Show another campaign, giving it a git repository if it has none."""
    app.state.camp_selected = ""
    app.state.camp_detail = None
    name = app.state.camp_name
    if name and name in campaign_names():
        err = ensure_repo(os.path.join(root(), name))  # campaigns made without a git repository get one
        if err:
            app.notify(err, "error")
    refresh()


def select_job(job_id):
    """Show the details of a run of the campaign shown: parameters, metrics, versions."""
    state = app.state
    state.camp_selected = job_id
    row = next((r for r in state.camp_jobs or [] if r["id"] == job_id), None)
    if row is None:
        state.camp_detail = None
        return
    sp = project(state.camp_name).open_job(id=job_id).sp()
    params = []
    for s, keys in sp.items():
        if isinstance(keys, dict):
            params += [{"name": "%s.%s" % (s, k), "value": str(v)} for k, v in keys.items()]
        else:
            params.append({"name": s, "value": str(keys)})
    doc = project(state.camp_name).open_job(id=job_id).doc()  # plain data: signac's synced lists can't be sent
    metrics = [{"name": k, "value": ", ".join("%.6g" % x for x in v) if isinstance(v, list) else
                ("%.6g" % v if isinstance(v, float) else str(v))} for k, v in (doc.get("metrics") or {}).items()]
    state.camp_detail = dict(row, params=params, metrics=metrics, canop=_version_text(doc.get("canop")),
                             physics=_physics_text(doc.get("physics")),
                             launched=doc.get("launched") or doc.get("submitted") or "")


def show_job(campaign, job_id, tab="view"):
    """Make this run the run of the studio.

    Its ini goes to the Run tab (edits go to it), its log to the Journal and its outputs to the
    Visualisation.
    """
    state = app.state
    proj = project(campaign)
    job = proj.open_job(id=job_id)
    ini = os.path.join(job.path, job_name(campaign, job) + ".ini")
    if not os.path.isfile(ini):
        inis = sorted(glob.glob(os.path.join(glob.escape(job.path), "*.ini")))
        ini = inis[0] if inis else write_job_ini(campaign, proj, job)  # a prepared run never written
    app.load_ini(ini)
    _update_editor_run()
    if state.camp_name != campaign:
        state.camp_name = campaign
    state.main_tab = tab


def show(job_id):
    """Make a run of the campaign shown the run of the studio (button of its details)."""
    show_job(app.state.camp_name, job_id)


def find_job(campaign, prefix):
    """Full id of the run of `campaign` whose id starts with `prefix`, or None."""
    ids = [job.id for job in project(campaign).find_jobs() if job.id.startswith(prefix or "\0")]
    return ids[0] if len(ids) == 1 else None


def summary(name, with_runs=True):
    """Campaign `name` as JSON data, for the MCP tools."""
    proj = project(name)
    columns, rows = jobs_table(name)
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    out = {"name": name, "path": proj.path, "created": proj.doc.get("created", ""),
           "kind": "outside" if proj.doc.get("kind") == "outside" else "sweep",
           "sweep": {".".join(n): list(v) for n, v in _plain(proj.doc.get("sweep", []))}, "n_runs": len(rows),
           "states": counts, "repository": repo_info(proj.path)}
    if with_runs:
        out["runs"] = [{"id": r["short"], "job_id": r["id"], "params": dict(zip(columns, r["values"])),
                        "state": r["state"],
                        "n_outputs": r["n_outputs"], "t_last": r["t"], "slurm_job": r["slurm_id"],
                        "elapsed_s": r["elapsed_s"],
                        "physics_commit": (_plain(proj.open_job(id=r["id"]).doc.get("physics")) or {}).get("short", ""),
                        "metrics": r["metrics"]} for r in rows]
    return out


def load_in_editor(job_id):
    """Load the ini of a run of the campaign shown into the editor."""
    state = app.state
    job = project(state.camp_name).open_job(id=job_id)  # replaces the editor (its ini is in each run launched)
    inis = sorted(glob.glob(os.path.join(glob.escape(job.path), "*.ini")))
    if inis:
        app.load_ini(inis[0])
        state.main_tab = "params"


def _on_new_sweep(**_):
    """Preview the number of runs of the sweep typed in the dialog of a new campaign."""
    state = app.state
    if not state.camp_new_dialog:
        return
    try:
        sweep = parse_sweep(state.camp_new_sweep or "")
    except ValueError as err:
        state.camp_new_preview = str(err)
        return
    n = 1
    for _, vals in sweep:
        n *= len(vals)
    unknown = [("%s.%s" % name) for name, _ in sweep
               if core.ini_get(state.ini_text or "", name[0].lower(), name[1].lower()) is None]
    if unknown:
        state.camp_new_preview = tr("%d run(s) — absents de l'ini de l'éditeur (seront ajoutés) : %s") % (
            n, ", ".join(unknown))
    else:
        state.camp_new_preview = tr("%d run(s)") % n


def create_campaign(name, base_text, base_path, sweep_text):
    """Make a campaign from a base ini and a sweep (cartesian product).

    Return (ok, message, number of runs).
    """
    name = (name or "").strip()
    if not NAME_RE.match(name):
        return False, tr("nom de campagne : lettres, chiffres, - et _ uniquement"), 0
    path = os.path.join(root(), name)
    if os.path.exists(path):
        return False, tr("la campagne %s existe déjà") % name, 0
    if not (base_text or "").strip():
        return False, tr("ini de base vide"), 0
    try:
        sweep = parse_sweep(sweep_text or "")
    except ValueError as err:
        return False, tr("paramètres : %s") % err, 0
    os.makedirs(path)
    proj = signac.init_project(path)
    install_flow(path)
    proj.doc["base_ini"] = base_text
    proj.doc["base_ini_path"] = base_path or ""
    proj.doc["sweep"] = [[list(n), vals] for n, vals in sweep]
    proj.doc["created"] = time.strftime("%Y-%m-%d %H:%M")
    for sp in state_points(sweep):
        job = proj.open_job(sp).init()
        write_job_ini(name, proj, job)
    err = ensure_repo(path)
    if err:
        return True, tr("campagne %s créée : %d run(s) préparé(s) ; %s") % (name, len(proj), err), len(proj)
    return True, tr("campagne %s créée : %d run(s) préparé(s), physique copiée de canoP dans %s") % (
        name, len(proj), os.path.join(path, PHYSICS)), len(proj)


def add_runs(name, sweep_text):
    """Add runs to an existing sweep campaign; return (ok, message, [new ids]).

    The runs are the cartesian product of the given values; those that already exist are skipped.
    """
    proj = project(name)
    if proj.doc.get("kind") == "outside":
        return False, tr("%s reçoit les runs de l'onglet Run : pas de balayage") % OUTSIDE, []
    try:
        sweep = parse_sweep(sweep_text or "")
    except ValueError as err:
        return False, tr("paramètres : %s") % err, []
    new = []
    for sp in state_points(sweep):
        job = proj.open_job(sp)
        if job in proj:
            continue
        job.init()
        write_job_ini(name, proj, job)
        new.append(job.id)
    # keep the sweep of the campaign up to date (columns of the table)
    known = {tuple(n): list(v) for n, v in _plain(proj.doc.get("sweep", []))}
    for n, vals in sweep:
        known.setdefault(tuple(n), [])
        known[tuple(n)] += [v for v in vals if v not in known[tuple(n)]]
    proj.doc["sweep"] = [[list(n), v] for n, v in known.items()]
    already = len(list(state_points(sweep))) - len(new)
    return True, tr("%d run(s) ajouté(s) à %s (%d déjà là)") % (len(new), name, already), new


def create():
    """Create the campaign of the dialog, with the ini of the editor as base."""
    state = app.state
    ok, msg, _ = create_campaign(state.camp_new_name, state.ini_text, state.ini_path, state.camp_new_sweep)
    if not ok:
        app.notify(msg[0].upper() + msg[1:] + ".", "error")
        return
    state.camp_new_dialog = False
    state.camp_names = campaign_names()
    state.camp_name = state.camp_new_name.strip()
    refresh()
    app.notify(msg[0].upper() + msg[1:] + ".", "success")


def submit_campaign(name, only=None):
    """Submit the prepared runs of a campaign with signac-flow ("python project.py submit -o run").

    The launch settings are those of the studio (sbatch only). `only` lists the job ids to submit
    (default: all the prepared runs). Return (ok, message, number submitted).
    """
    settings = app.current_settings()
    if settings.launcher != "sbatch":
        return False, tr("les campagnes se lancent avec le lanceur sbatch (panneau Exécution)"), 0
    if not settings.executable():
        return False, tr("pas d'exécutable %s : compilez d'abord") % settings.exe_name, 0
    proj = project(name)
    install_flow(proj.path)
    _slurm["time"] = 0.0
    _, rows = jobs_table(name)
    todo = [r["id"] for r in rows if r["state"] == "préparé" and (only is None or r["id"] in only)]
    if not todo:
        return False, tr("aucun run préparé à lancer dans %s") % name, 0
    # the physics of the campaign: committed if changed, its commit copied in each run (canoP_physics/,
    # relative: project.py starts canoP in the run directory); its versions at the top of each ini
    try:
        physics, version = prepare_launch(name, proj)
        lines = version_lines(name, version, physics)
        for job_id in todo:
            job = proj.open_job(id=job_id)
            path = os.path.join(job.path, job_name(name, job) + ".ini")
            if not os.path.isfile(path):
                inis = sorted(glob.glob(os.path.join(glob.escape(job.path), "*.ini")))
                path = inis[0] if inis else write_job_ini(name, proj, job)
            with open(path, encoding="utf-8", errors="replace") as fd:
                text = fd.read()
            with open(path, "w", encoding="utf-8") as fd:
                fd.write(with_versions(text, lines))
            copy_physics(proj.path, physics, job.path)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
        return False, tr("refusé : %s") % err, 0
    doc = launch_doc()
    doc["env_setup"] = doc["env_setup"].rstrip("\n") + "\n" + physics_env()
    doc["physics"] = physics
    proj.doc["launch"] = doc
    code, out = flow(name, "submit", "-o", "run", "-j", *todo)
    submitted = out.count("Submitting cluster job")
    if code == 0 and submitted:
        for job_id in todo:
            job = proj.open_job(id=job_id)
            job.doc["submitted"] = time.strftime("%Y-%m-%d %H:%M:%S")
            job.doc["canop"] = version
            job.doc["physics"] = physics_doc(name, physics)
    _slurm["time"] = 0.0
    if code != 0 or not submitted:
        last = [line for line in out.strip().splitlines() if line.strip()][-3:]
        return False, tr("signac-flow submit : %s") % (" | ".join(last) or tr("rien soumis (code %d)") % code), 0
    try:
        launch_commit(proj.path, "launch: %d run(s) of %s\n\ncanoP %s, physics %s\nruns: %s" % (
            submitted, name, version.get("commit", "?"), physics, ", ".join(j[:8] for j in todo)))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
        app.notify(tr("Runs soumis, mais le commit du lancement a échoué : %s") % err, "warning")
    return True, tr("%d run(s) soumis avec signac-flow (python project.py submit), physique %s") % (
        submitted, physics[:9]), submitted


def submit_prepared():
    """Submit the prepared runs of the campaign shown (button of the dialog)."""
    state = app.state
    state.camp_submit_dialog = False
    ok, msg, _ = submit_campaign(state.camp_name)
    refresh()
    app.notify(msg[0].upper() + msg[1:] + ".", "success" if ok else "error")


_metrics = {"proc": None}


def _compute_metrics(name, rows):
    """Compute the missing metrics of finished runs in the background (project.py run -o metrics)."""
    proc = _metrics["proc"]
    if proc is not None and proc.poll() is None:
        return
    if any(r["state"] == "terminé" and not r["metrics"] for r in rows):
        _metrics["proc"] = flow(name, "run", "-o", "metrics", wait=False)


def delete():
    """Delete the campaign shown: its signac project and all its runs, outputs included.

    Its Slurm jobs still queued or running are cancelled (scancel) first. hors-campagne cannot be
    deleted.
    """
    state = app.state
    state.camp_delete_dialog = False
    name = state.camp_name
    if not name:
        return
    if name == OUTSIDE:
        app.notify(tr("La campagne %s ne peut pas être supprimée (supprimez ses runs un par un).") % OUTSIDE, "error")
        return
    path = os.path.realpath(os.path.join(root(), name))
    if os.path.dirname(path) != os.path.realpath(root()) or not os.path.isdir(os.path.join(path, ".signac")):
        app.notify(tr("Refusé : %s n'est pas une campagne.") % path, "error")
        return
    _slurm["time"] = 0.0  # fresh Slurm states
    _, rows = jobs_table(name)
    alive = [r["job_id"] for r in rows if r["state"] in ("en file", "en cours") and r["job_id"].isdigit()]
    if alive:
        try:
            q = subprocess.run(["scancel"] + alive, env=core.clean_env(), capture_output=True, text=True,
                               timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as err:
            app.notify(tr("Refusé : scancel impossible (%s), rien n'a été supprimé.") % err, "error")
            return
        if q.returncode != 0:
            app.notify(tr("Refusé : scancel a échoué (%s), rien n'a été supprimé.")
                       % (q.stderr.strip() or q.returncode), "error")
            return
        time.sleep(1.0)  # let the cancelled jobs stop writing in their directories
    if state.view_run and os.path.realpath(state.view_run).startswith(path + os.sep):
        state.view_run = ""  # the run shown is in the campaign
    try:
        shutil.rmtree(path)
    except OSError as err:
        app.notify(tr("Suppression incomplète de %s : %s") % (path, err), "error")
    else:
        if alive:
            msg = tr("Campagne %s supprimée (%d run(s), %d job(s) Slurm annulé(s)).") % (name, len(rows),
                                                                                        len(alive))
        else:
            msg = tr("Campagne %s supprimée (%d run(s)).") % (name, len(rows))
        app.notify(msg, "success")
    state.camp_name = ""
    refresh()


# --------------------------------------------------------------------------
# version of canoP of a run: git state of the sources when the executable was
# built by the studio (validated when the build succeeds), else at launch
# --------------------------------------------------------------------------

BUILD_INFO = "canoP_build_commit.json"


def git_state(source):
    """Git state of the sources: {commit, short, branch, modified, submodules, time}, or {}."""
    # read only: no optional locks. git status otherwise takes .git/index.lock to refresh the index, and a
    # git killed by the timeout on a slow file system would leave it behind, blocking the user's commits
    env = dict(core.clean_env(), GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        q = subprocess.run(["git", "-C", source] + list(args), env=env, capture_output=True,
                           text=True, timeout=20, check=False)
        # rstrip: the first line of status and submodule status starts with a column of state
        return q.stdout.rstrip() if q.returncode == 0 else None
    try:
        commit = git("rev-parse", "HEAD")
        if not commit:
            return {}
        # without scanning the files of the submodules (~30 s on GPFS, more than the timeout): their
        # commits come from "submodule status" below
        modified = [line[3:] for line in (git("status", "--porcelain", "--untracked-files=no",
                                              "--ignore-submodules=dirty") or "").splitlines()]
        subs = []
        for line in (git("submodule", "status") or "").splitlines():
            parts = line[1:].split()
            if len(parts) >= 2:
                subs.append({"path": parts[1], "commit": parts[0], "short": parts[0][:9],
                             "describe": parts[2].strip("()") if len(parts) > 2 else ""})
        return {"commit": commit, "short": commit[:9], "branch": git("rev-parse", "--abbrev-ref", "HEAD") or "",
                "modified": modified, "submodules": subs, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    except (OSError, subprocess.TimeoutExpired):
        return {}


_build_watch = {"job": None, "state": None}


def _record_build_commit():
    """Record the state of the sources of the executable; called every few seconds.

    The state is noted when a build starts, and kept for the executable when the build succeeds.
    """
    job = app.driver.jobs.get("build")
    if job is None:
        return
    st = job.state
    build = app.current_settings().build
    pending = os.path.join(build, "." + BUILD_INFO + ".pending")
    if job is not _build_watch["job"] and st in ("running", "pending"):
        info = git_state(app.current_settings().source)
        if info:
            os.makedirs(build, exist_ok=True)
            with open(pending, "w", encoding="utf-8") as fd:
                json.dump(dict(info, dim=app.current_settings().dim, variant=app.current_settings().variant,
                           cmake=app.current_settings().cmake_args()), fd, indent=1)
    elif job is _build_watch["job"] and _build_watch["state"] in ("running", "pending") and \
            st not in ("running", "pending"):
        try:
            if st == "finished":
                os.replace(pending, os.path.join(build, BUILD_INFO))
            else:
                os.remove(pending)
        except OSError:
            pass
    _build_watch.update(job=job, state=st)


def canop_version():
    """Version of canoP for a run launched now.

    It is the state of the sources recorded when the studio built the executable, else their current
    state.
    """
    settings = app.current_settings()
    exe = settings.executable()
    try:
        with open(os.path.join(settings.build, BUILD_INFO), encoding="utf-8") as fd:
            info = json.load(fd)
        if info.get("dim") == settings.dim and exe and os.path.getmtime(exe) <= \
                os.path.getmtime(os.path.join(settings.build, BUILD_INFO)) + 5:
            return dict(info, source="compilation du studio")
    except (OSError, ValueError):
        pass
    info = git_state(settings.source)  # built elsewhere (or before the studio recorded it)
    return dict(info, source="sources au lancement (compilation hors du studio)",
                variant=settings.variant) if info else {}


def _source_label(source):
    """Origin of the version of canoP (canop_version) as shown: it stays in French in the job documents."""
    return {"compilation du studio": tr("compilation du studio"),
            "sources au lancement (compilation hors du studio)":
                tr("sources au lancement (compilation hors du studio)")}.get(source, source)


def _version_text(v):
    """Version of canoP of a run as shown in its details, or None."""
    if not v:
        return None
    text = {"commit": v.get("commit", ""), "short": v.get("short", ""), "branch": v.get("branch", ""),
            "modified": v.get("modified", []), "n_modified": len(v.get("modified", [])),
            "source": _source_label(v.get("source", "")) + (" — build %s" % v["variant"] if v.get("variant") else ""),
            "time": v.get("time", ""),
            "submodules": ", ".join("%s %s" % (os.path.basename(x["path"]), x.get("describe") or x["short"])
                                    for x in v.get("submodules", []))}
    return text


# --------------------------------------------------------------------------
# versioning of a campaign: its directory is a git repository with its own physics (physics/,
# copied from the canoP sources when the campaign is made: the Python files compiled by the runs),
# the inis and views of the runs, analysis.py, and the files of signac and signac-flow. At each
# launch, the physics is committed if it changed (the physics commit of the run), the versions are
# written at the top of the ini of the run, the physics of that commit is copied into the run
# directory (canoP_physics/, CANOP_PHYSICS_DIR of the job), then the rest is committed (commit of
# the launch). See REPO_README.
# --------------------------------------------------------------------------

PHYSICS = "physics"  # the physics of the campaign (edited by the user)
RUN_PHYSICS = "canoP_physics"  # the physics of a run: that of its commit, copied at its launch
VERSION_MARK = "# [canoP studio]"  # lines of the versions at the top of the ini of a run

REPO_IGNORE = """\
# canoP studio: the versioned files of the campaign (README.md). Not versioned: the outputs, the
# logs, canoP_physics/ of the runs (copied from this repository at their launch), the caches
*
!/.gitignore
!/README.md
!/project.py
!/analysis.py
!/signac.rc
!/signac_project_document.json
!/.signac/
!/.signac/config
!/templates/
!/templates/**
!/physics/
!/physics/**
!/workspace/
!/workspace/*/
!/workspace/*/*.ini
!/workspace/*/canoP_view.py
!/workspace/*/canoP_fields.py
!/workspace/*/signac_statepoint.json
!/workspace/*/signac_job_document.json
__pycache__/
*.pyc
"""

REPO_README = """\
# Campaign {name} (canoP studio)

Git repository of the campaign, kept by canoP studio: each launch of a run makes a commit in it.

Versioned:

- `physics/`: the physics of the campaign, all the Python files compiled by pykokkos when the runs
  are launched. Copied from the canoP sources when the campaign was made: the physics of the
  campaign is changed here, not in the canoP sources.
- `workspace/<id>/`: the ini of each run, its view (`canoP_view.py`, `canoP_fields.py`), its signac
  state point and job document (`signac_statepoint.json`, `signac_job_document.json`).
- `analysis.py` (Analysis tab), the signac-flow project (`project.py`, `templates/`),
  `.signac/config` and `signac_project_document.json` (base ini, sweep, settings of the last
  submission).

Not versioned: the outputs and logs of the runs, `workspace/<id>/canoP_physics/`.

## A launch

1. If `physics/` changed since the previous launch, a commit "physics: ...".
2. At the top of the ini of the run, `# [canoP studio]` lines: the commit of canoP (that of the
   build of the executable) and the commit of the physics (in this repository).
3. The physics of that commit is copied into `workspace/<id>/canoP_physics/`; the job reads it
   through the variable `CANOP_PHYSICS_DIR`. Changing `physics/` afterwards does not change a run
   already launched.
4. A commit "launch: ...": the inis, views and documents.

The signac document of each run (`signac_job_document.json`) also keeps both commits (`canop`,
`physics`).

## Reproduce

1. canoP at the commit written in the ini of the run, built by the studio:

       git clone <canoP repository> canoP
       git -C canoP checkout <canoP commit>
       git -C canoP submodule update --init --recursive

2. This repository in the campaigns of that canoP (the directory `_campaigns` next to the build
   directory, `_build` by default):

       git clone <this repository> canoP/_campaigns/{name}

   For the physics of an older launch: `git checkout <commit>`, then a branch
   (`git switch -c reproduction`). The studio does not launch from a detached commit.
3. In the studio, campaign {name}: "Prepare again" sets the submitted runs that have no files
   (those of the clone) back to prepared, then "Launch the prepared runs". A single run: Run tab,
   "Run".
"""

_repo_cache = {}  # campaign path: (time, summary of its repository)
_exe_cache = {}  # (executable, mtime): whether it reads CANOP_PHYSICS_DIR


def _git(path, *args, check=True, binary=False, timeout=120):
    """Output of git in the repository `path`: stripped text, or bytes if binary.

    On failure, raise RuntimeError, or return None when check is False.
    """
    q = subprocess.run(["git", "-C", path] + list(args), env=core.clean_env(), capture_output=True,
                       text=not binary, timeout=timeout, check=False)
    if q.returncode != 0:
        if check:
            err = q.stderr if isinstance(q.stderr, str) else q.stderr.decode(errors="replace")
            raise RuntimeError(tr("git %s : %s") % (args[0], " | ".join(err.strip().splitlines()[-2:])
                                                    or "code %d" % q.returncode))
        return None
    return q.stdout if binary else q.stdout.rstrip()  # rstrip: status lines start with a column


def _commit(path, message, *paths):
    """Commit the staged changes (only those of `paths`, if given).

    The author is the user (git config), else canoP studio.
    """
    ident = [] if _git(path, "config", "user.email", check=False) else \
        ["-c", "user.name=canoP studio", "-c", "user.email=canop-studio@localhost"]
    _git(path, *ident, "commit", "-q", "--no-verify", "-m", message, *(["--"] + list(paths) if paths else []))


def _staged(path, *paths):
    """Whether changes of `paths` (all by default) are staged."""
    return _git(path, "diff", "--cached", "--quiet", *(["--"] + list(paths) if paths else []), check=False) is None


def _files_text(files, prefix=""):
    """Short list of file names for a commit message: at most 6, then (+n)."""
    names = [f[len(prefix):] if prefix and f.startswith(prefix) else f for f in files]
    return ", ".join(names[:6]) + (" (+%d)" % (len(names) - 6) if len(names) > 6 else "")


def ensure_repo(path):
    """Make the campaign directory a git repository with its own physics, unless it is one already.

    physics/ is copied from the canoP sources, then a first commit is made. Return an error message,
    or None.
    """
    if os.path.isdir(os.path.join(path, ".git")) and _git(path, "rev-parse", "-q", "--verify", "HEAD", check=False):
        return None
    name = os.path.basename(path.rstrip("/"))
    source = app.current_settings().source
    try:
        if not os.path.isdir(os.path.join(path, PHYSICS)):
            shutil.copytree(os.path.join(source, PHYSICS), os.path.join(path, PHYSICS),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for rel, text in ((".gitignore", REPO_IGNORE), ("README.md", REPO_README.format(name=name))):
            if not os.path.exists(os.path.join(path, rel)):
                with open(os.path.join(path, rel), "w", encoding="utf-8") as fd:
                    fd.write(text)
        if not os.path.isdir(os.path.join(path, ".git")):
            _git(path, "init", "-q")
        _git(path, "add", "-A")
        v = git_state(source)
        changed = [f for f in v.get("modified", []) if f.startswith(PHYSICS + "/")]
        _commit(path, "campaign %s: repository created\n\nphysics copied from the canoP sources %s (%s)%s" % (
            name, v.get("commit", "?"), v.get("branch", "?"),
            "\nfiles of the physics modified in these sources: " + ", ".join(changed) if changed else ""))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
        return tr("dépôt git de la campagne %s : %s") % (name, err)
    _repo_cache.pop(path, None)
    return None


def physics_commit(path):
    """Commit the physics of the campaign if it changed; return the last commit that changed it."""
    if not _git(path, "symbolic-ref", "-q", "HEAD", check=False):
        raise RuntimeError(tr("le dépôt %s est sur un commit détaché : créez une branche avant de lancer "
                              "(git -C %s switch -c <nom>)") % (path, path))
    _git(path, "add", "-A", "--", PHYSICS)
    if _staged(path, PHYSICS):
        files = _git(path, "diff", "--cached", "--name-only", "--", PHYSICS).splitlines()
        _commit(path, "physics: %s" % _files_text(files, PHYSICS + "/"), PHYSICS)
    commit = _git(path, "log", "-1", "--format=%H", "--", PHYSICS)
    if not commit:
        raise RuntimeError(tr("pas de physique (%s/) dans le dépôt %s") % (PHYSICS, path))
    _repo_cache.pop(path, None)
    return commit


def launch_commit(path, message):
    """Commit the versioned files of the campaign except the physics; return the commit.

    The physics is committed by physics_commit only, so a change saved after a launch belongs to the
    next launch.
    """
    _git(path, "add", "-A", "--", ".", ":(exclude)%s" % PHYSICS)
    if _staged(path):
        _commit(path, message)
    _repo_cache.pop(path, None)
    return _git(path, "rev-parse", "HEAD")


def copy_physics(path, commit, run_dir):
    """Copy the physics of a commit of the campaign into <run_dir>/canoP_physics, replacing it.

    This is what the job runs, whatever happens to physics/ after its launch.
    """
    data = _git(path, "archive", "--format=tar", commit, PHYSICS, binary=True)
    target = os.path.join(run_dir, RUN_PHYSICS)
    tmp = target + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = []
        for m in tar.getmembers():
            if m.name.startswith(PHYSICS + "/"):
                m.name = m.name[len(PHYSICS) + 1:]
                members.append(m)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(tmp, members=members, filter="data")
        else:
            tar.extractall(tmp, members=members)  # nosec: an archive of the campaign's own repository
    with open(os.path.join(tmp, ".commit"), "w", encoding="utf-8") as fd:
        fd.write(commit + "\n")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)


def physics_env(run_dir=None):
    """Environment lines of a job, so that canoP reads the physics copied into its run directory.

    The path is relative to the directory where canoP starts when run_dir is None.
    """
    return ("# the physics of this launch, copied from the git repository of the campaign (canoP studio)\n"
            "export CANOP_PHYSICS_DIR=%s" % shlex.quote(os.path.join(run_dir, RUN_PHYSICS) if run_dir else RUN_PHYSICS))


def exe_reads_physics_dir(exe):
    """Whether the canoP executable reads CANOP_PHYSICS_DIR.

    An executable that does not would run the physics of the canoP sources, not that of the campaign.
    """
    try:
        key = (exe, os.path.getmtime(exe))
        if key not in _exe_cache:
            with open(exe, "rb") as fd:
                _exe_cache[key] = b"CANOP_PHYSICS_DIR" in fd.read()
        return _exe_cache[key]
    except (OSError, TypeError):
        return False


# origin of the version of canoP (canop_version) in the version lines, which are always in English
_SOURCE_EN = {"compilation du studio": "build of the studio",
              "sources au lancement (compilation hors du studio)": "sources at launch (built outside the studio)"}


def version_lines(campaign, canop, physics):
    """Comment lines at the top of the ini of a run: the versions of its launch, to reproduce it.

    They are in English whatever the language of the studio: the content of the files does not depend on it.
    """
    canop = canop or {}
    subs = ", ".join("%s %s" % (os.path.basename(s["path"]), s.get("commit", "")) for s in canop.get("submodules", []))
    # changes to the physics of the canoP sources do not concern the run
    mods = [f for f in canop.get("modified", []) if not f.startswith(PHYSICS + "/")]
    source = canop.get("source") or ""
    lines = ["launched on %s (lines rewritten at each launch)" % time.strftime("%Y-%m-%d %H:%M:%S"),
             "canoP %s (%s, %s)" % (canop.get("commit") or "unknown", canop.get("branch") or "?",
                                    _SOURCE_EN.get(source, source))]
    if subs:
        lines.append("  submodules: %s" % subs)
    if mods:
        lines.append("  + %d modified file(s) not committed: %s" % (len(mods), _files_text(mods)))
    lines += ["physics %s of the git repository of the campaign %s" % (physics, campaign),
              "reproduce: canoP built at this commit, the campaign at this commit of the physics (README.md "
              "of the campaign)"]
    return ["%s %s" % (VERSION_MARK, line) for line in lines]


def with_versions(text, lines):
    """The ini with the version lines at its top, replacing the previous ones."""
    body = [line for line in (text or "").splitlines() if not line.startswith(VERSION_MARK)]
    return "\n".join(list(lines) + body) + "\n"


def repo_info(path, max_age=30.0):
    """Summary of the repository of a campaign, cached, or None when it is not a repository.

    It gives HEAD, the commit of the physics and the files of the physics changed since.
    """
    cached = _repo_cache.get(path)
    if cached and time.time() - cached[0] < max_age:
        return cached[1]
    info = None
    if os.path.isdir(os.path.join(path, ".git")):
        try:
            head = _git(path, "rev-parse", "-q", "--verify", "HEAD", check=False) or ""
            phys = _git(path, "log", "-1", "--format=%H", "--", PHYSICS, check=False) or ""
            status = _git(path, "status", "--porcelain", "--", PHYSICS, check=False) or ""
            changed = [line[3:] for line in status.splitlines() if line[3:]]
            info = {"head": head, "head_short": head[:9], "physics": phys, "physics_short": phys[:9],
                    "branch": _git(path, "symbolic-ref", "-q", "--short", "HEAD", check=False) or "",
                    "physics_changed": changed, "n_physics_changed": len(changed),
                    "physics_dir": os.path.join(path, PHYSICS)}
        except (OSError, subprocess.TimeoutExpired):
            info = None
    _repo_cache[path] = (time.time(), info)
    return info


def physics_root():
    """Directory whose physics/ the run of the editor uses: its campaign, else the canoP sources.

    Used to scan the parameters of the physics.
    """
    campaign, _ = editor_job()
    if campaign:
        path = os.path.join(root(), campaign)
        if os.path.isfile(os.path.join(path, PHYSICS, "__init__.py")):
            return path
    return app.current_settings().source


def prepare_launch(campaign, proj):
    """Prepare a launch: repository of the campaign, commit of its physics, version of canoP.

    Return (physics commit, canoP version); raise RuntimeError with the reason of a refusal.
    """
    settings = app.current_settings()
    exe = settings.executable()
    if exe and not exe_reads_physics_dir(exe):
        raise RuntimeError(tr("%s ne lit pas la physique de la campagne (CANOP_PHYSICS_DIR) : recompilez canoP")
                           % settings.exe_name)
    err = ensure_repo(proj.path)
    if err:
        raise RuntimeError(err)
    try:
        commit = physics_commit(proj.path)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(tr("git trop lent (%s)") % e) from None
    return commit, canop_version()


def physics_doc(campaign, commit):
    """Physics version recorded in the job document of a run."""
    return {"commit": commit, "short": commit[:9], "campaign": campaign, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def _physics_text(p):
    """Physics version of a run as shown in its details, or None."""
    if not p:
        return None
    return {"commit": p.get("commit", ""), "short": p.get("short", ""), "campaign": p.get("campaign", "")}


def reset_names(rows):
    """Ids of the submitted runs that left no file at all, which can be prepared again.

    Such runs come from a clone of the repository, or were cancelled before they started.
    """
    return [r["id"] for r in rows if r["state"] == "échoué" and not r.get("traces")]


def reset_runs(name):
    """Prepare again the runs submitted without any file; return (ok, message, number).

    The record of their launch (dates, versions, metrics) moves to doc["history"]: metrics left there
    (those of a clone, made elsewhere) would stop project.py from computing those of the new run.
    """
    proj = project(name)
    _, rows = jobs_table(name)
    ids = reset_names(rows)
    for job_id in ids:
        job = proj.open_job(id=job_id)
        doc = _plain(job.doc())
        past = {k: doc[k] for k in ("submitted", "launched", "canop", "physics", "metrics") if k in doc}
        if past:
            job.doc["history"] = list(_plain(doc.get("history")) or []) + [past]
        for k in past:
            del job.doc[k]
    if not ids:
        return False, tr("aucun run soumis sans fichier dans %s") % name, 0
    return True, tr("%d run(s) de %s à nouveau préparé(s)") % (len(ids), name), len(ids)


def reset_prepared():
    """Prepare again the runs of the campaign shown that left no file (button of the dialog)."""
    state = app.state
    state.camp_reset_dialog = False
    ok, msg, _ = reset_runs(state.camp_name)
    refresh()
    app.notify(msg[0].upper() + msg[1:] + ".", "success" if ok else "error")


def _alive_ids(rows):
    """Slurm ids of the rows queued or running."""
    return [r["slurm_id"] for r in rows if r["state"] in ("en file", "en cours") and r["slurm_id"]]


def _scancel(ids):
    """Cancel Slurm jobs; return (ok, error message)."""
    if not ids:
        return True, ""
    try:
        q = subprocess.run(["scancel"] + ids, env=core.clean_env(), capture_output=True, text=True, timeout=30,
                           check=False)
    except (OSError, subprocess.TimeoutExpired) as err:
        return False, str(err)
    return q.returncode == 0, q.stderr.strip()


def stop_named(name):
    """Cancel the runs of a campaign still queued or running; return (ok, message, number)."""
    _slurm["time"] = 0.0
    _, rows = jobs_table(name)
    ids = _alive_ids(rows)
    ok, err = _scancel(ids)
    direct = [r for r in rows if r["running"] and not r["slurm_id"]]
    if direct:  # a run of the Run tab with the direct launcher
        app.driver.jobs["run"].stop()
    _slurm["time"] = 0.0
    if not ok:
        return False, tr("scancel a échoué : %s") % err, 0
    return True, tr("%d run(s) arrêté(s)") % (len(ids) + len(direct)), len(ids) + len(direct)


def stop_campaign():
    """Cancel the runs of the campaign shown still queued or running."""
    state = app.state
    state.camp_stop_dialog = False
    ok, msg, _ = stop_named(state.camp_name)
    refresh()
    app.notify(msg[0].upper() + msg[1:], "success" if ok else "error")


def delete_job(job_id):
    """Delete one run of the campaign shown (cancelled first if still in Slurm)."""
    state = app.state
    state.camp_job_delete_dialog = False
    proj = project(state.camp_name)
    job = proj.open_job(id=job_id)
    _slurm["time"] = 0.0
    _, rows = jobs_table(state.camp_name)
    row = next((r for r in rows if r["id"] == job_id), None)
    if row is None:
        return
    ok, err = _scancel(_alive_ids([row]))
    if not ok:
        app.notify(tr("Refusé : scancel a échoué (%s), rien n'a été supprimé.") % err, "error")
        return
    if row["running"] and not row["job_id"]:
        app.driver.jobs["run"].stop()
    if _alive_ids([row]) or row["running"]:
        time.sleep(1.0)  # let it stop writing
    if state.view_run and os.path.realpath(state.view_run) == os.path.realpath(job.path):
        state.view_run = ""
    if state.jr_path and os.path.dirname(state.jr_path) == job.path:
        state.jr_path = state.jr_run_path = ""
    _, bound = editor_job()
    if bound is not None and bound.id == job.id:  # the run of the editor: empty the Run tab
        state.ini_path = ""
        state.ini_saved = ""
        state.ini_text = ""
        state.example_choice = None
    try:
        job.remove()
    except OSError as err:
        app.notify(tr("Suppression incomplète : %s") % err, "error")
    else:
        app.notify(tr("Run %s supprimé.") % job_id[:8], "success")
    state.camp_selected, state.camp_detail = "", None
    _update_editor_run()
    refresh()


def journal(job_id):
    """Show the log of a run of the campaign shown in the Journal."""
    job = project(app.state.camp_name).open_job(id=job_id)
    app.ctrl.journal_show(os.path.join(job.path, core.RUN_LOG), "%s / %s" % (app.state.camp_name, job_id[:8]))


def editor_job():
    """Return (campaign, job) of the run whose ini is in the editor, or (None, None)."""
    path = app.state.ini_path or ""
    if not path:
        return None, None
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(root()))
    parts = rel.split(os.sep)
    if len(parts) == 4 and parts[1] == "workspace" and not rel.startswith(".."):
        try:
            proj = project(parts[0])
            job = proj.open_job(id=parts[2])
            if job in proj:
                return parts[0], job
        except Exception:
            pass
    return None, None


def _update_editor_run(**_):
    """Make the run of the editor the run of the whole studio.

    The Journal shows its log and the Visualisation its outputs (nothing when the editor has no run).
    """
    state = app.state
    campaign, job = editor_job()
    doc = {} if job is None else _plain(job.doc())
    state.editor_run = None if job is None else {
        "campaign": campaign, "id": job.id, "short": job.id[:8], "path": job.path, "ini": state.ini_path,
        "canop": (doc.get("canop") or {}).get("short", ""), "physics": (doc.get("physics") or {}).get("short", "")}
    _load_run_launch()
    ic = _ic()
    if ic.get("shown") and ic.get("dir") and (state.view_run or "") == ic["dir"] and \
            (state.ini_path or "") == ic.get("ini_path"):
        return  # the initial condition of this ini stays shown, until « Revenir au run »
    path = job.path if job is not None else ""
    if (state.view_run or "") != path:
        state.view_run = path
        clear_view()
        # load the run's outputs now: when view_run ends up at the value it had before (the same run
        # selected again), trame sees no change and its handler would not reload what clear_view removed
        app.on_view_run(path)
    log = os.path.join(job.path, core.RUN_LOG) if job is not None else ""
    if (state.jr_run_path if "jr_run_path" in state else "") != log and getattr(app.ctrl, "journal_set_run", None):
        app.ctrl.journal_set_run(log, "%s / %s" % (campaign, job.id[:8]) if job is not None else "")


def clear_view():
    """Remove what the 3D view shows: mesh, edges and overlays of the previous run.

    A run without outputs yet must show nothing. Its outputs, if any, are loaded right after by the
    view_run handler of canop_app.
    """
    state = app.state
    state.mesh = None
    state.edges = None
    state.has_data = False
    state.time_values = []
    view = getattr(app, "canop_view", None)
    modules = []
    try:  # the view still loaded (the previous run's) and the one of the new run
        previous = view._loaded.get(view.VIEW_FILE, {}).get("module")
        modules = [m for m in (previous, view.module(view.VIEW_FILE)) if m is not None]
    except Exception:
        pass
    for module in modules:
        for key, value in getattr(module, "DEFAULTS", {}).items():  # overlay data (e.g. stream_lines): None
            if value is None and key in state:
                state[key] = None


def _on_editor_text(ini_text=None, **_):
    """Write the edits of a bound run to its ini (file and job document)."""
    _, job = editor_job()
    if job is None or ini_text is None:
        return
    path = app.state.ini_path
    try:
        with open(path, encoding="utf-8", errors="replace") as fd:
            if fd.read() == ini_text:
                return
    except OSError:
        pass
    with open(path, "w", encoding="utf-8") as fd:
        fd.write(ini_text)
    job.doc["ini"] = ini_text
    app.state.ini_saved = ini_text  # it is saved, in the run


def _clear_outputs(campaign, job, texts):
    """Remove the outputs and the metrics of a previous launch of the run (before relaunching it).

    The metrics of the new launch are computed when it finishes, only if the run has none.
    """
    if "metrics" in job.doc:
        del job.doc["metrics"]
    for text in texts:
        out_dir = os.path.normpath(os.path.join(job.path, core.ini_get(text, "output", "outputDir", "./") or "./"))
        prefix = core.output_prefix(text, out_dir)
        patterns = [glob.escape(prefix) + "_iter*", glob.escape(prefix) + "_main.xmf",
                    "." + glob.escape(prefix) + "_studio_live.xmf"]
        for pattern in patterns:
            for f in glob.glob(os.path.join(glob.escape(out_dir), pattern)):
                try:
                    os.remove(f)
                except OSError:
                    pass
    for name in (core.RUN_LOG, "canoP_job.id"):
        try:
            os.remove(os.path.join(job.path, name))
        except OSError:
            pass


def run_settings(job):
    """Settings of the studio to launch this run from the Run tab.

    They use its run directory and its own execution settings (processes, threads, and the
    --nodes/--time/--partition #SBATCH lines).
    """
    settings = app.current_settings()
    own = own_launch(job)
    lines = settings.slurm_options.splitlines()
    for key, names in (("nodes", ("--nodes", "-N")), ("time", ("--time", "-t")), ("partition", ("--partition", "-p"))):
        if own.get(key) not in (None, ""):
            lines = [l for l in lines if not re.match(r"\s*#SBATCH\s+(%s)\b" % "|".join(names), l)]
            lines.append("#SBATCH --%s=%s" % (key, own[key]))
    return dataclasses.replace(settings, run_dir=job.path, slurm_options="\n".join(lines),
                               nprocs=int(own.get("nprocs", settings.nprocs) or 1),
                               omp_threads=int(own.get("omp_threads", settings.omp_threads) or 0),
                               gpus_per_task=int(own.get("gpus_per_task", settings.gpus_per_task) or 1))


RUN_LAUNCH_KEYS = ("nprocs", "omp_threads", "nodes", "time", "partition", "gpus_per_task")


def _load_run_launch():
    """Fill the execution section of the Run tab for the run of the editor."""
    state = app.state
    _, job = editor_job()
    if job is None:
        state.run_launch, state.run_launch_defaults, state.run_launch_effective = {}, {}, None
        return
    doc = _plain(job.doc.get("launch")) or {}
    state.run_launch = {k: "" if doc.get(k) is None else str(doc[k]) for k in RUN_LAUNCH_KEYS}
    sp = job.sp().get("launch")
    sp = dict(sp) if isinstance(sp, dict) else {}
    settings = app.current_settings()
    studio = {"nprocs": settings.nprocs, "omp_threads": settings.omp_threads,
              "nodes": _slurm_option(settings.slurm_options, "--nodes", "-N") or "",
              "time": _slurm_option(settings.slurm_options, "--time", "-t") or "",
              "partition": _slurm_option(settings.slurm_options, "--partition", "-p") or "",
              "gpus_per_task": settings.gpus_per_task}
    state.run_launch_defaults = {k: str(sp.get(k, studio[k])) for k in RUN_LAUNCH_KEYS}
    state.run_launch_effective = _effective_text(job)


def _effective_text(job):
    """Resources requested from Slurm for a run, as shown in the Run tab."""
    r = resources(job)
    return tr("%d processus x %d threads = %d cœurs%s, %s nœud(s), %s, %s") % (
        r["nprocs"], max(r["omp_threads"], 1), r["cores"], ", %d GPU" % r["gpus"] if r["gpus"] else "", r["nodes"],
        r["time"] or tr("durée non fixée"), r["partition"] or tr("partition par défaut"))


def _on_run_launch(run_launch=None, **_):
    """Save the execution settings of the Run tab in the job document of the run of the editor."""
    _, job = editor_job()
    if job is None or not isinstance(run_launch, dict):
        return
    clean = {}
    for k in RUN_LAUNCH_KEYS:
        v = str(run_launch.get(k, "") or "").strip()
        if not v:
            continue
        if k in ("nprocs", "omp_threads", "nodes", "gpus_per_task"):
            try:
                v = int(v)
            except ValueError:
                app.notify(tr("%s : un entier est attendu (%r)") % (k, v), "error")
                continue
        clean[k] = v
    if clean != (_plain(job.doc.get("launch")) or {}):
        job.doc["launch"] = clean
        app.state.run_launch_effective = _effective_text(job)


def launch_editor_run():
    """Run tab: (re)launch in place the run bound to the editor, with its ini as edited."""
    state = app.state
    campaign, job = editor_job()
    if job is None:
        app.notify(tr("Chargez d'abord cet ini dans une campagne (« Charger dans la campagne »)."), "error")
        return
    if app.driver.busy("run"):
        app.notify(tr("Un run de l'onglet Run tourne déjà : arrêtez-le d'abord."), "error")
        return
    proj = project(campaign)
    _slurm["time"] = 0.0
    _, rows = jobs_table(campaign)
    row = next((r for r in rows if r["id"] == job.id), None)
    if row and row["state"] in ("en file", "en cours"):
        app.notify(tr("Ce run est encore %s dans Slurm : arrêtez-le d'abord.") % state_label(row["state"]), "error")
        return
    text = state.ini_text or ""
    if not text.strip():
        app.notify(tr("L'éditeur est vide."), "error")
        return
    # the physics of the campaign: committed if changed, its commit copied in the run; the versions at
    # the top of the ini (also in the editor)
    try:
        physics, version = prepare_launch(campaign, proj)
        text = with_versions(text, version_lines(campaign, version, physics))
        copy_physics(proj.path, physics, job.path)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
        app.notify(tr("Refusé : %s") % err, "error")
        return
    _clear_outputs(campaign, job, [job_ini_text(proj, job), text])
    job.doc["ini"] = text
    if state.ini_text != text:
        state.ini_text = text
    if os.path.realpath(state.view_run or "") == os.path.realpath(job.path):
        app.results.forget()
        state.has_data = False
        state.time_values = []
    settings = run_settings(job)
    settings = dataclasses.replace(settings, env_setup=settings.env_setup.rstrip("\n") + "\n" + physics_env(job.path))
    ok, msg = app.driver.start_run(settings, text, job_name(campaign, job))
    app.notify(msg, "info" if ok else "error")
    if not ok:
        return
    job.doc["launched"] = time.strftime("%Y-%m-%d %H:%M:%S")
    job.doc["canop"] = version
    job.doc["physics"] = physics_doc(campaign, physics)
    try:
        launch_commit(proj.path, "launch: %s (run %s)\n\ncanoP %s, physics %s" % (
            job_name(campaign, job), job.id[:8], version.get("commit", "?"), physics))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
        app.notify(tr("Run lancé, mais le commit du lancement a échoué : %s") % err, "warning")
    state.log_tab = "run"
    _ic()["shown"] = False  # the Visualisation follows the run launched
    _update_editor_run()
    _resend_journal()
    state.main_tab = "params"
    app.update_jobs()
    if state.camp_name == campaign:
        refresh()


def _resend_journal():
    """Make the Journal send the whole log again."""
    module = getattr(app, "canop_journal", None)
    if module is not None:
        module._resend()  # new log of a relaunched run


def add_to_campaign():
    """Run tab: make a new run of the chosen campaign with the editor's ini and bind the editor to it."""
    state = app.state
    text = state.ini_text or ""
    if not text.strip():
        app.notify(tr("L'éditeur est vide."), "error")
        return
    target = state.camp_target or OUTSIDE
    proj = ensure_outside() if target == OUTSIDE else project(target)
    campaign, bound = editor_job()
    if bound is not None:
        name = bound.sp().get("name") or campaign
    else:
        name = os.path.splitext(os.path.basename(state.ini_path))[0] if state.ini_path else "run"
    # "uid": two runs made in the same second must be two jobs (signac identifies a job by its state point)
    job = proj.open_job({"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "uid": secrets.token_hex(4)}).init()
    job.doc["ini"] = text
    job.doc["from"] = state.ini_path or ""
    ini = os.path.join(job.path, job_name(target, job) + ".ini")
    with open(ini, "w", encoding="utf-8") as fd:
        fd.write(text)
    app.load_ini(ini)  # the editor is now bound to the new run
    _update_editor_run()
    state.camp_name = target
    refresh()
    app.notify(tr("Run %s créé dans %s : vous pouvez le lancer.") % (job.id[:8], target), "success")


def stop_editor_run():
    """Stop the run launched from the Run tab."""
    job = app.driver.jobs.get("run")
    if job is not None and job.active:
        job.stop()
        app.notify(tr("Run arrêté."), "warning")
    app.update_jobs()


# --------------------------------------------------------------------------
# Run tab: the refined initial condition alone (no time step, not versioned)
# --------------------------------------------------------------------------

IC_DIR = "condition_initiale"  # in the run directory, or in the campaign when the editor has no run
IC_VIEW_FILES = ("canoP_view.py", "canoP_fields.py")  # links to those of the run: the same view
IC_KEEP = IC_VIEW_FILES + ("canoP_view.json",)  # kept from one generation to the next


def _ic():
    """State of the last generation of an initial condition, kept through the reloads of this module.

    It holds its directory, its driver job, the ini path of the editor, and whether it is shown.
    """
    return app.__dict__.setdefault("_canop_ic", {})


def ic_place():
    """Return (campaign, run or None, directory) of the initial condition of the ini of the editor.

    The directory is in the run bound to the editor, else in the campaign chosen to load it into. It is
    not versioned: the .gitignore of a campaign keeps only the files of REPO_IGNORE.
    """
    campaign, job = editor_job()
    if job is not None:
        return campaign, job, os.path.join(job.path, IC_DIR)
    target = app.state.camp_target or OUTSIDE
    proj = ensure_outside() if target == OUTSIDE else project(target)
    return target, None, os.path.join(proj.path, IC_DIR)


def ic_physics(campaign):
    """Physics of the initial condition: that of the campaign as it is now, neither committed nor copied.

    None means the physics of the sources, for a campaign without its own physics/.
    """
    path = os.path.join(root(), campaign, PHYSICS)
    return path if os.path.isfile(os.path.join(path, "__init__.py")) else None


def ic_text(text):
    """Ini of the initial condition alone, without any time step.

    canoP then writes one output at the end: the initial condition refined level by level up to
    amr.max_refine, in the directory of the run.
    """
    text = with_versions(text, ["# initial condition only (canoP studio): simulation.nstepmax = 0, current physics of "
                                "the campaign, not versioned"])
    text = core.ini_set(text, "simulation", "nstepmax", "0")
    if core.ini_get(text, "run", "nstepmax") is not None:  # read instead of simulation.nstepmax
        text = core.ini_set(text, "run", "nstepmax", "0")
    if str(core.ini_get(text, "io", "save_count", "") or "").strip() == "0":  # no output at all
        text = core.ini_set(text, "io", "save_count", "1")
    if (core.ini_get(text, "output", "outputDir", "./") or "./").strip() not in ("./", "."):
        text = core.ini_set(text, "output", "outputDir", "./")
    return text


def _prepare_ic_dir(ic_dir, job):
    """Empty the directory of the initial condition, except its view.

    Its view files are links to those of the run (made from the templates when the run has none yet),
    and its view settings start from those of the run.
    """
    real_root = os.path.realpath(root()) + os.sep
    if os.path.basename(ic_dir) != IC_DIR or not os.path.realpath(ic_dir).startswith(real_root):
        raise OSError(tr("dossier inattendu : %s") % ic_dir)
    os.makedirs(ic_dir, exist_ok=True)
    for name in os.listdir(ic_dir):
        if name in IC_KEEP:
            continue
        path = os.path.join(ic_dir, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    if job is None:
        return  # the view files: made from the templates when shown
    templates = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_view")
    for name in IC_VIEW_FILES:
        run_file, link = os.path.join(job.path, name), os.path.join(ic_dir, name)
        if not os.path.exists(run_file):
            shutil.copyfile(os.path.join(templates, name), run_file)
        target = os.path.join("..", name)
        if os.path.islink(link) and os.readlink(link) == target:
            continue
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(target, link)
    run_view, ic_view = os.path.join(job.path, "canoP_view.json"), os.path.join(ic_dir, "canoP_view.json")
    if os.path.isfile(run_view) and not os.path.exists(ic_view):
        shutil.copyfile(run_view, ic_view)


def show_dir(path):
    """Show the outputs of a directory in the Visualisation (nothing until it has some)."""
    state = app.state
    if (state.view_run or "") != path:
        state.view_run = path
    clear_view()
    app.on_view_run(path)


def generate_initial_condition():
    """Run tab: compute the refined initial condition of the ini of the editor alone, and show it.

    No time step is made. The run is not launched, its outputs are kept and nothing is committed: the
    physics is that of the campaign as it is now, and the outputs go to <run>/condition_initiale (not
    versioned).
    """
    state = app.state
    text = state.ini_text or ""
    if not text.strip():
        app.notify(tr("L'éditeur est vide."), "error")
        return
    if app.driver.busy("run"):
        app.notify(tr("Un run de l'onglet Run tourne déjà : arrêtez-le d'abord."), "error")
        return
    try:
        campaign, job, ic_dir = ic_place()
    except Exception as err:  # signac, git of a new hors-campagne
        app.notify(tr("Condition initiale impossible : %s") % err, "error")
        return
    settings = run_settings(job) if job is not None else app.current_settings()
    physics = ic_physics(campaign)
    exe = settings.executable()
    if physics and exe and not exe_reads_physics_dir(exe):
        app.notify(tr("Refusé : %s ne lit pas la physique de la campagne (CANOP_PHYSICS_DIR) : recompilez canoP")
                   % settings.exe_name, "error")
        return
    try:
        _prepare_ic_dir(ic_dir, job)
    except OSError as err:
        app.notify(tr("Condition initiale impossible : %s") % err, "error")
        return
    env = settings.env_setup.rstrip("\n")
    if physics:
        env += ("\n# initial condition only: the current physics of the campaign %s (not versioned)\n"
                "export CANOP_PHYSICS_DIR=%s" % (campaign, shlex.quote(physics)))
    settings = dataclasses.replace(settings, run_dir=ic_dir, env_setup=env)
    base = job_name(campaign, job) if job is not None else app.run_name()
    ok, msg = app.driver.start_run(settings, ic_text(text), "ci-" + base)
    if not ok:
        app.notify(msg, "error")
        return
    ic = _ic()
    if not ic.get("shown") or (state.view_run or "") != ic.get("dir"):
        ic["previous"] = state.view_run or ""
    ic.update(dir=ic_dir, job=app.driver.jobs.get("run"), ini_path=state.ini_path or "", shown=True)
    show_dir(ic_dir)
    label = tr("%s / %s / condition initiale") % (campaign, job.id[:8]) if job is not None else \
        tr("%s / condition initiale") % campaign
    if getattr(app.ctrl, "journal_set_run", None):
        app.ctrl.journal_set_run(os.path.join(ic_dir, core.RUN_LOG), label)
    _resend_journal()
    state.log_tab = "run"
    if physics:
        app.notify(tr("Condition initiale seule (0 pas de temps, rien de commité), physique %s : %s. Elle "
                      "s'affiche dans Visualisation à la fin.") % (os.path.relpath(physics, root()), msg), "info")
    else:
        app.notify(tr("Condition initiale seule (0 pas de temps, rien de commité), physique des sources : %s. "
                      "Elle s'affiche dans Visualisation à la fin.") % msg, "info")
    app.update_jobs()


def _ic_check():
    """At the end of a generation, show its initial condition or report its failure.

    The initial condition is loaded even when the Visualisation does not follow the run.
    """
    ic = _ic()
    job = ic.get("job")
    if job is None or job.active:
        return
    ic["job"] = None
    st = job.state
    if st != "finished":
        app.notify(tr("Condition initiale : %s, voir le Journal (%s)") % (st, os.path.join(ic["dir"], core.RUN_LOG)),
                   "error")
        return
    if (app.state.view_run or "") == ic["dir"] and not app.state.has_data:
        app.load_results(go_last=True, reset_camera=True, quiet=True)
    app.notify(tr("Condition initiale prête : onglet Visualisation (%s).") % ic["dir"], "success")


def ic_back():
    """Leave the initial condition: the Visualisation shows the run of the editor again."""
    ic = _ic()
    ic["shown"] = False
    _, job = editor_job()
    if job is None:
        show_dir(ic.get("previous", ""))
    _update_editor_run()


def old_build_runs():
    """Run directories in <build>/runs, outside the campaigns, that can be imported into hors-campagne."""
    folder = os.path.join(app.current_settings().build, "runs")
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, d) for d in sorted(os.listdir(folder))
            if os.path.isdir(os.path.join(folder, d)) and not os.path.islink(os.path.join(folder, d))
            and glob.glob(os.path.join(glob.escape(os.path.join(folder, d)), "*.ini"))]


def import_build_runs():
    """Move the runs of <build>/runs into hors-campagne (a rename on the same disk)."""
    proj = ensure_outside()
    moved, errors = 0, []
    for src in old_build_runs():
        alive = core.slurm_jobs_alive(src)
        if alive:
            errors.append(tr("%s : job Slurm %s encore actif") % (os.path.basename(src), ", ".join(alive)))
            continue
        ini = sorted(glob.glob(os.path.join(glob.escape(src), "*.ini")))[0]
        with open(ini, encoding="utf-8", errors="replace") as fd:
            text = fd.read()
        sp = {"name": os.path.basename(src),
              "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(ini))),
              "imported": True}
        job = proj.open_job(sp)
        try:
            os.makedirs(os.path.dirname(job.path), exist_ok=True)
            os.rename(src, job.path)
        except OSError as err:
            errors.append(tr("%s : %s") % (os.path.basename(src), err))
            continue
        job.init()
        job.doc["ini"] = text
        job.doc["ini_path"] = ini
        if app.state.view_run and os.path.realpath(app.state.view_run) == os.path.realpath(src):
            app.state.view_run = job.path
        moved += 1
    refresh()
    if errors:
        app.notify(tr("%d run(s) importé(s) dans %s ; %s") % (moved, OUTSIDE, " | ".join(errors)), "error")
    else:
        app.notify(tr("%d run(s) importé(s) dans %s") % (moved, OUTSIDE), "success")


# --------------------------------------------------------------------------
# Run tab: header with launch / stop, examples and the ini of the run
# (called by canop_app.params_tab)
# --------------------------------------------------------------------------


def run_header():
    """Build the header of the Run tab: launch / stop, examples, target campaign, ini of the run."""
    v3, html, ctrl = app.v3, app.html, app.ctrl
    with html.Div(classes="d-flex align-center ga-3 flex-wrap"):
        run_buttons()
        v3.VAutocomplete(label=tr("Exemples fournis avec le code"), v_model=("example_choice",), items=("examples",),
                         density="compact", hide_details=True, style="max-width: 380px; min-width: 260px",
                         update_modelValue=(ctrl.load_example, "[$event]"))
        v3.VSelect(v_if="ini_text", v_model=("camp_target",), items=("camp_names",), label=tr("Campagne"),
                   density="compact", hide_details=True, style="max-width: 220px; min-width: 160px")
        v3.VBtn(tr("Charger dans la campagne"), v_if="ini_text", click=ctrl.add_to_campaign, size="small",
                variant="tonal", prepend_icon="mdi-plus-box-multiple",
                title=tr("Crée un nouveau run de cette campagne avec l'ini de l'éditeur"))
    with html.Div(classes="text-caption mono mt-2", style="word-break: break-all"):
        html.Div(tr("Éditeur vide : choisissez un exemple, ou « Charger dans l'éditeur » un run d'une campagne."),
                 v_if="!ini_text", classes="text-medium-emphasis")
        with html.Div(v_else_if="editor_run"):
            html.Span("Run {{ editor_run.campaign }} / {{ editor_run.short }}", classes="font-weight-bold")
            html.Span(tr(" — les modifications sont écrites dans {{ editor_run.ini }} ; « Lancer » relance ce run "
                         "sur place."))
            html.Div(tr("Dernier lancement : canoP {{ editor_run.canop || '?' }}, physique {{ editor_run.physics }} "
                        "(dépôt git de la campagne)"), v_if="editor_run.physics", classes="text-medium-emphasis")
        with html.Div(v_else=True):
            html.Span(tr("Pas de run"), classes="font-weight-bold")
            html.Span(tr("{{ ini_path ? ' (base : ' + ini_path + ')' : '' }} — chargez cet ini dans une campagne "
                         "pour pouvoir le lancer."))
    with html.Div(v_if="view_run && view_run.endsWith('/%s')" % IC_DIR, classes="d-flex align-center ga-2 mt-1"):
        v3.VIcon("mdi-grid", size="small", color="primary")
        html.Span(tr("Visualisation : la condition initiale seule (0 pas de temps, non versionnée), dans "
                     "{{ view_run }}"), classes="text-caption mono", style="word-break: break-all")
        v3.VBtn(tr("Revenir au run"), click=ctrl.ic_back, size="x-small", variant="tonal",
                prepend_icon="mdi-arrow-left")
    # execution of this run: the submission script, not the ini
    with html.Div(v_if="editor_run", classes="mt-3"):
        html.Div(tr("Exécution de ce run (script de soumission, pas l'ini) — vide : valeur par défaut, en gris"),
                 classes="text-subtitle-2 mb-1")
        with html.Div(classes="d-flex ga-2 flex-wrap align-center"):
            for key, label, width in (("nprocs", tr("Processus MPI"), 130), ("omp_threads", tr("Threads OpenMP"), 140),
                                      ("nodes", tr("Nœuds"), 100), ("time", tr("Durée (--time)"), 150),
                                      ("partition", "Partition", 160),
                                      ("gpus_per_task", tr("GPU / processus"), 130)):
                v3.VTextField(label=label, model_value=("run_launch.%s" % key,),
                              v_if="kokkos_is_gpu" if key == "gpus_per_task" else None,
                              update_modelValue="run_launch = Object.assign({}, run_launch, {%s: $event})" % key,
                              placeholder=("run_launch_defaults.%s" % key,), persistent_placeholder=True,
                              density="compact", hide_details=True, style="max-width: %dpx" % width)
        html.Div(tr("Demandé à Slurm : {{ run_launch_effective }}"), v_if="run_launch_effective",
                 classes="text-caption mt-1")


def run_buttons():
    """Build the buttons of the Run tab (launch, initial condition, stop) and the run state."""
    v3, html, ctrl = app.v3, app.html, app.ctrl
    with html.Div(classes="d-flex align-center ga-2"):
        v3.VBtn(tr("Lancer"), click=ctrl.run_editor, prepend_icon="mdi-play", color="primary", size="small",
                disabled=("!executable || !editor_run || run_state === 'running' || run_state === 'pending'",),
                title=tr("Relance sur place le run dont l'ini est dans l'éditeur"))
        v3.VBtn(tr("Condition initiale"), click=ctrl.run_ic, prepend_icon="mdi-grid", color="primary",
                variant="tonal", size="small", disabled=("!executable || !ini_text || run_state === 'running' || "
                                                         "run_state === 'pending'",),
                title=tr("Calcule seulement la condition initiale raffinée de l'ini de l'éditeur (0 pas de temps), "
                         "sans lancer le run ni versionner, et l'affiche dans Visualisation"))
        v3.VBtn(tr("Arrêter"), click=ctrl.stop_editor, prepend_icon="mdi-stop", color="error", variant="tonal",
                size="small", disabled=("run_state !== 'running' && run_state !== 'pending'",))
        v3.VChip(tr("run : {{ run_state }}"), v_show="run_state", size="small",
                 color=("{finished: 'success', running: 'primary', pending: 'warning', failed: 'error', "
                        "cancelled: 'grey'}[run_state] || 'grey'",), variant="flat")


# --------------------------------------------------------------------------
# periodic updates: build commit, initial condition, table of the campaign
# shown, and outputs of the run shown while it is in Slurm
# --------------------------------------------------------------------------


async def _watch(token):
    """Every 5 s: record the build commit, check the initial condition, refresh the table if shown."""
    while _token["value"] == token:
        await asyncio.sleep(5.0)
        try:
            _record_build_commit()
        except Exception:
            pass
        try:
            with app.state:
                _ic_check()
        except Exception:
            pass
        if app.state.main_tab == "campaign":
            try:
                with app.state:
                    refresh()
            except Exception:
                pass


def _shown_run_in_slurm():
    """Whether the run shown is a campaign run still queued or running in Slurm.

    Such a run is submitted by signac-flow, so the run follow of canop_app does not see it.
    """
    path = app.state.view_run or ""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(root())) if path else ".."
    parts = rel.split(os.sep)
    if len(parts) != 3 or parts[1] != "workspace" or rel.startswith(".."):
        return False
    try:
        job = project(parts[0]).open_job(id=parts[2])
    except Exception:
        return False
    try:
        with open(os.path.join(job.path, "canoP_job.id"), encoding="utf-8") as fd:
            file_id = fd.read().strip()
    except OSError:
        file_id = ""
    return bool(_slurm_of(job, file_id)[1])


async def _follow(token):
    """Load the new outputs of the run shown while it is queued or running in Slurm."""
    while _token["value"] == token:
        await asyncio.sleep(3.0)
        try:
            state = app.state
            if state.follow and app.results is not None and not app.driver.busy("run") and _shown_run_in_slurm():
                with state:
                    app.load_results(go_last=not state.anim_playing if "anim_playing" in state else True,
                                     quiet=True)
        except Exception:
            pass


_token = {"value": 0}


def start_watch():
    """Start the watchers; a reload or a new bind of this module replaces them."""
    token = getattr(app, "_canop_campaign_watch", 0) + 1
    app._canop_campaign_watch = token
    _token["value"] = token
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_watch(token))
        loop.create_task(_follow(token))
    except RuntimeError:  # studio starting: no event loop yet
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_watch(token)))
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_follow(token)))


# --------------------------------------------------------------------------
# interface
# --------------------------------------------------------------------------


def campaign_tab():
    """Build the Campagne tab: runs of the campaign, details of the selected run, dialogs."""
    v3, html, ctrl = app.v3, app.html, app.ctrl
    with v3.VContainer(fluid=True, classes="pa-3 d-flex flex-column", style="height: 100%"):
        with html.Div(classes="d-flex align-center ga-2 mb-2"):
            v3.VSelect(v_model=("camp_name",), items=("camp_names",), label=tr("Campagne"), density="compact",
                       hide_details=True, style="max-width: 320px", no_data_text=tr("aucune campagne"))
            v3.VBtn(icon="mdi-refresh", click=ctrl.camp_refresh, size="small", variant="text", title=tr("Rafraîchir"))
            v3.VBtn(tr("Nouvelle campagne"), click="camp_new_dialog = true", size="small", variant="tonal",
                    prepend_icon="mdi-plus")
            v3.VBtn(tr("Supprimer"), click="camp_delete_dialog = true", size="small", variant="tonal", color="error",
                    prepend_icon="mdi-delete", disabled=("!camp_name || camp_name === camp_outside",),
                    title=tr("hors-campagne ne peut pas être supprimée"))
            v3.VBtn(tr("Importer les runs de _build/runs ({{ camp_import_n }})"), v_if="camp_import_n",
                    click=ctrl.camp_import, size="small", variant="tonal", prepend_icon="mdi-import")
            v3.VBtn(tr("Préparer à nouveau ({{ camp_info.n_reset }})"), v_if="camp_info && camp_info.n_reset",
                    click="camp_reset_dialog = true", size="small", variant="tonal", prepend_icon="mdi-restore",
                    title=tr("Les runs soumis qui n'ont laissé aucun fichier (clone du dépôt, annulés avant de "
                             "démarrer) redeviennent préparés"))
            v3.VSpacer()
            v3.VBtn(tr("Lancer les runs préparés ({{ camp_info ? camp_info.n_prepared : 0 }})"),
                    v_if="!camp_info || !camp_info.outside",
                    click="camp_submit_dialog = true", size="small", color="primary",
                    prepend_icon="mdi-rocket-launch", disabled=("!camp_info || !camp_info.n_prepared",))
            v3.VBtn(tr("Arrêter ({{ camp_info ? camp_info.n_alive : 0 }})"), click="camp_stop_dialog = true",
                    size="small", color="error", variant="tonal", prepend_icon="mdi-stop",
                    disabled=("!camp_info || !camp_info.n_alive",))
        html.Div(tr("{{ camp_info.n }} run(s) : {{ camp_info.counts }} — {{ camp_info.path }}"), v_if="camp_info",
                 classes="text-caption mono", style="word-break: break-all")
        with html.Div(v_if="camp_info && camp_info.repo", classes="text-caption mb-2"):
            html.Span(tr("Dépôt git "), classes="font-weight-bold")
            html.Span("{{ camp_info.repo.branch }} {{ camp_info.repo.head_short }}", classes="mono",
                      title=("camp_info.repo.head",))
            html.Span(tr(" — physique "))
            html.Span("{{ camp_info.repo.physics_short }}", classes="mono", title=("camp_info.repo.physics",))
            html.Span(" ({{ camp_info.repo.physics_dir }})", classes="mono text-medium-emphasis")
            v3.VChip(tr("{{ camp_info.repo.n_physics_changed }} fichier(s) de la physique modifié(s), commités au "
                        "prochain lancement"), v_if="camp_info.repo.n_physics_changed", size="x-small",
                     color="warning", variant="tonal", classes="ml-1",
                     title=("camp_info.repo.physics_changed.join('\\n')",))
        html.Div(tr("Pas de dépôt git pour cette campagne (créé au prochain lancement)."),
                 v_if="camp_info && !camp_info.repo", classes="text-caption text-medium-emphasis mb-2")
        html.Div(tr("Créez une campagne : l'ini de l'éditeur sert de base, et vous indiquez les paramètres à faire "
                    "varier."), v_if="!camp_names.length", classes="text-caption text-medium-emphasis")
        with html.Div(classes="d-flex ga-3", style="flex: 1 1 auto; min-height: 0", v_if="camp_info"):
            # jobs
            with v3.VCard(variant="outlined", classes="scroll-pane", style="flex: 1 1 60%; min-width: 0"):
                with v3.VTable(density="compact", hover=True, fixed_header=True):
                    with html.Thead():
                        with html.Tr():
                            html.Th("Run")
                            html.Th("{{ c }}", v_for="c in camp_columns", key="c", classes="mono")
                            for title in (tr("État"), tr("Sorties"), "t"):
                                html.Th(title)
                    with html.Tbody():
                        with html.Tr(v_for="r in camp_jobs", key="r.id", click=(ctrl.camp_select_job, "[r.id]"),
                                     style=("r.id === camp_selected ? 'cursor: pointer; background: "
                                            "rgba(var(--v-theme-primary), 0.12)' : 'cursor: pointer'",)):
                            with html.Td(classes="mono text-caption"):
                                html.Span("{{ r.short }}")
                                v3.VIcon("mdi-eye", v_if="r.path === view_run", size="x-small", color="primary",
                                         classes="ml-1", title=tr("affiché dans la visualisation"))
                            html.Td("{{ v }}", v_for="(v, i) in r.values", key="i", classes="mono")
                            with html.Td():
                                v3.VChip("{{ r.state_label }}", color=("r.color",), size="x-small", variant="flat")
                            html.Td("{{ r.n_outputs }}", classes="text-right")
                            html.Td("{{ r.t }}", classes="mono text-right")
            # selected job
            with v3.VCard(variant="outlined", classes="pa-3 scroll-pane", style="flex: 1 1 40%; min-width: 0"):
                html.Div(tr("Sélectionnez un run de la campagne."), v_if="!camp_detail",
                         classes="text-caption text-medium-emphasis")
                with html.Div(v_if="camp_detail"):
                    with html.Div(classes="d-flex align-center ga-2 mb-1"):
                        html.Span("{{ camp_detail.short }}", classes="text-subtitle-1 font-weight-bold mono")
                        v3.VChip("{{ camp_detail.state_label }}", color=("camp_detail.color",), size="small",
                                 variant="flat")
                        v3.VChip("job {{ camp_detail.job_id }}", v_if="camp_detail.job_id", size="small",
                                 variant="outlined")
                    html.Div("{{ camp_detail.path }}", classes="text-caption mono mb-2",
                             style="word-break: break-all")
                    html.Div(tr("{{ camp_detail.n_outputs }} sortie(s){{ camp_detail.t ? ', dernière à t = ' + "
                                "camp_detail.t : '' }}"
                                "{{ camp_detail.launched ? ' — lancé le ' + camp_detail.launched : '' }}"),
                             classes="text-caption mb-1")
                    with html.Div(v_if="camp_detail.canop", classes="text-caption mb-2"):
                        html.Span("canoP ", classes="font-weight-bold")
                        html.Span("{{ camp_detail.canop.short }}", classes="mono", title=("camp_detail.canop.commit",))
                        html.Span(" ({{ camp_detail.canop.branch }})", v_if="camp_detail.canop.branch")
                        v3.VChip(tr("{{ camp_detail.canop.n_modified }} fichier(s) modifié(s)"),
                                 v_if="camp_detail.canop.n_modified", size="x-small", color="warning",
                                 variant="tonal", classes="ml-1",
                                 title=("camp_detail.canop.modified.join('\\n')",))
                        html.Div("{{ camp_detail.canop.submodules }}", v_if="camp_detail.canop.submodules",
                                 classes="mono")
                        html.Div("{{ camp_detail.canop.source }}{{ camp_detail.canop.time ? ', ' + "
                                 "camp_detail.canop.time : '' }}", classes="text-medium-emphasis")
                    with html.Div(v_if="camp_detail.physics", classes="text-caption mb-2"):
                        html.Span(tr("physique "), classes="font-weight-bold")
                        html.Span("{{ camp_detail.physics.short }}", classes="mono",
                                  title=("camp_detail.physics.commit",))
                        html.Span(tr(" (dépôt git de la campagne {{ camp_detail.physics.campaign }}, copiée dans "
                                     "canoP_physics/ du run)"))
                    # state: the French run state, not its label
                    html.Div(tr("Version de canoP : pas encore lancé."),
                             v_if="!camp_detail.canop && camp_detail.state === 'préparé'",
                             classes="text-caption text-medium-emphasis mb-2")
                    html.Div(tr("Version de canoP : non enregistrée (lancé avant que le studio la note)."),
                             v_else_if="!camp_detail.canop", classes="text-caption text-medium-emphasis mb-2")
                    with html.Div(classes="d-flex ga-2 mb-3"):
                        with v3.VBtn(click=(ctrl.camp_show, "[camp_detail.id]"), color="primary", size="small",
                                     title=tr("Ce run dans les onglets Run (son ini), Journal et Visualisation")):
                            v3.VIcon("mdi-file-cog", size="small", classes="mr-1")
                            v3.VIcon("mdi-text-box-outline", size="small", classes="mr-1")
                            v3.VIcon("mdi-cube-outline", size="small", classes="mr-2")
                            html.Span(tr("Visualiser"))
                        v3.VBtn(tr("Supprimer"), click="camp_job_delete_dialog = true", size="small",
                                variant="tonal", color="error", prepend_icon="mdi-delete")
                    html.Div(tr("Ce run"), v_if="camp_info.outside", classes="text-subtitle-2 mb-1")
                    html.Div(tr("Paramètres de ce run (différences avec l'ini de base)"), v_else=True,
                             classes="text-subtitle-2 mb-1")
                    with v3.VTable(density="compact"):
                        with html.Tbody():
                            with html.Tr(v_for="p in camp_detail.params", key="p.name"):
                                html.Td("{{ p.name }}", classes="mono")
                                html.Td("{{ p.value }}", classes="mono font-weight-bold")
                    with html.Div(v_if="camp_detail.metrics && camp_detail.metrics.length", classes="mt-3"):
                        html.Div(tr("Métriques (python project.py run -o metrics)"), classes="text-subtitle-2 mb-1")
                        with v3.VTable(density="compact"):
                            with html.Tbody():
                                with html.Tr(v_for="m in camp_detail.metrics", key="m.name"):
                                    html.Td("{{ m.name }}", classes="mono")
                                    html.Td("{{ m.value }}", classes="mono")
                    html.Div(tr("Base : {{ camp_info.base }}"), v_if="camp_info.base",
                             classes="text-caption mono mt-2", style="word-break: break-all")
    # new campaign
    with v3.VDialog(v_model=("camp_new_dialog",), max_width=640):
        with v3.VCard():
            v3.VCardTitle(tr("Nouvelle campagne"))
            with v3.VCardText():
                html.Div(tr("Base : l'ini de l'éditeur ({{ ini_path || 'sans fichier' }})."),
                         classes="text-caption mb-3", style="word-break: break-all")
                v3.VTextField(v_model=("camp_new_name",), label=tr("Nom (lettres, chiffres, - et _)"),
                              density="compact", classes="mb-3")
                v3.VTextarea(v_model=("camp_new_sweep",), label=tr("Paramètres à faire varier"), rows=5,
                             classes="mono", placeholder="simulation.cfl = 0.4, 0.6, 0.8\namr.max_refine = 5, 6",
                             persistent_placeholder=True,
                             hint=tr("une ligne par paramètre : section.clé = v1, v2, … (produit cartésien)"),
                             persistent_hint=True)
                html.Div("{{ camp_new_preview }}", classes="text-caption mt-3")
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_new_dialog = false", variant="text")
                v3.VBtn(tr("Créer"), click=ctrl.camp_create, color="primary", variant="flat")
    # stop the campaign
    with v3.VDialog(v_model=("camp_stop_dialog",), max_width=520):
        with v3.VCard():
            v3.VCardTitle(tr("Arrêter {{ camp_info ? camp_info.n_alive : 0 }} run(s) ?"))
            with v3.VCardText():
                html.Div(tr("Les runs de {{ camp_name }} en file ou en cours sont annulés (scancel). Leurs fichiers "
                            "restent."))
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_stop_dialog = false", variant="text")
                v3.VBtn(tr("Arrêter"), click=ctrl.camp_stop, color="error", variant="flat")
    # delete one run
    with v3.VDialog(v_model=("camp_job_delete_dialog",), max_width=560):
        with v3.VCard():
            v3.VCardTitle(tr("Supprimer le run {{ camp_detail ? camp_detail.short : '' }} ?"))
            with v3.VCardText():
                html.Div(tr("Le run et ses sorties seront supprimés définitivement (annulé d'abord s'il est encore "
                            "dans Slurm) :"))
                html.Div("{{ camp_detail ? camp_detail.path : '' }}", classes="mono my-2",
                         style="word-break: break-all")
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_job_delete_dialog = false", variant="text")
                v3.VBtn(tr("Supprimer"), click=(ctrl.camp_delete_job, "[camp_detail.id]"), color="error",
                        variant="flat")
    # delete the campaign
    with v3.VDialog(v_model=("camp_delete_dialog",), max_width=560):
        with v3.VCard():
            v3.VCardTitle(tr("Supprimer la campagne {{ camp_name }} ?"))
            with v3.VCardText():
                html.Div(tr("La campagne et ses {{ camp_info ? camp_info.n : 0 }} run(s), sorties comprises, seront "
                            "supprimés définitivement :"))
                html.Div("{{ camp_info ? camp_info.path : '' }}", classes="mono my-2", style="word-break: break-all")
                html.Div(tr("Les runs encore en file ou en cours dans Slurm sont d'abord annulés (scancel)."),
                         classes="text-caption")
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_delete_dialog = false", variant="text")
                v3.VBtn(tr("Supprimer"), click=ctrl.camp_delete, color="error", variant="flat")
    # prepare again the runs submitted without any file
    with v3.VDialog(v_model=("camp_reset_dialog",), max_width=560):
        with v3.VCard():
            v3.VCardTitle(tr("Préparer à nouveau {{ camp_info ? camp_info.n_reset : 0 }} run(s) ?"))
            with v3.VCardText():
                html.Div(tr("Les runs de {{ camp_name }} soumis qui n'ont laissé aucun fichier (ni journal, ni "
                            "sortie : un clone du dépôt de la campagne, ou annulés avant de démarrer) redeviennent "
                            "préparés. Leur lancement précédent reste dans leur document (history)."))
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_reset_dialog = false", variant="text")
                v3.VBtn(tr("Préparer"), click=ctrl.camp_reset, color="primary", variant="flat")
    # submission
    with v3.VDialog(v_model=("camp_submit_dialog",), max_width=520):
        with v3.VCard():
            v3.VCardTitle(tr("Lancer {{ camp_info ? camp_info.n_prepared : 0 }} run(s) ?"))
            with v3.VCardText():
                html.Div(tr("Chaque run préparé de la campagne {{ camp_name }} est soumis à Slurm avec les réglages "
                            "du panneau Exécution (processus, options #SBATCH)."))
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(tr("Annuler"), click="camp_submit_dialog = false", variant="text")
                v3.VBtn(tr("Lancer"), click=ctrl.camp_submit, color="primary", variant="flat")
