# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analyse tab of canoP studio: a graph of a metric of the runs of a campaign against a parameter.

The metrics are those of the signac job documents (job.doc["metrics"]), computed by the operation
"metrics" of the campaign's project.py.

What is computed and shown beside the graph is defined by the campaign's own <campaign>/analysis.py
(analyse, draw, panel), copied from tools/trame/campaign_template/analysis.py when the campaign is
created. This module loads it and reloads it when it changes, rebuilding the interface through the
open connection; a file that raises an error is reported and the template is used instead.

The running studio reloads this file as soon as it is saved.
"""

import asyncio
import base64
import importlib.util
import io
import math
import os
import shutil

from canop_i18n import tr

app = None  # the canop_app module, set by bind()

ANALYSIS_FILE = "analysis.py"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "campaign_template", ANALYSIS_FILE)

DEFAULTS = {"an_params": [], "an_metrics": [], "an_x": None, "an_y": None, "an_logx": False, "an_logy": True,
            "an_plot": None, "an_result": None, "an_info": "", "an_source": ""}

_loaded = {}  # path of an analysis.py -> {"mtime", "module", "reported"}
_ui = {"stamp": None}  # (path, mtime) of the analysis the interface was built with


def bind(application):
    """Attach this module to the studio (the canop_app module): state defaults, handlers, watcher."""
    global app
    app = application
    for key, value in DEFAULTS.items():
        if key not in app.state:
            app.state[key] = value
    app.ctrl.an_refresh = refresh
    done = app.__dict__.setdefault("_canop_analysis_registered", set())
    handlers = {
        "inputs": lambda: app.state.change("an_x", "an_y", "an_logx", "an_logy")(lambda **kw: _redraw()),
        "campaign": lambda: app.state.change("camp_name")(lambda **kw: _on_campaign()),
        "tab": lambda: app.state.change("main_tab")(lambda **kw: _on_tab(**kw)),
    }
    for key, register in handlers.items():
        if key not in done:
            register()
            done.add(key)
    start_watch()


# --------------------------------------------------------------------------
# the campaign's analysis.py
# --------------------------------------------------------------------------


def source(name):
    """Path of the analysis.py of campaign `name` (copied from the template if missing), or the template."""
    if not name:
        return TEMPLATE
    path = os.path.join(app.canop_campaign.root(), name, ANALYSIS_FILE)
    if not os.path.exists(path) and os.path.isdir(os.path.dirname(path)):
        try:
            shutil.copyfile(TEMPLATE, path)
        except OSError:
            return TEMPLATE
    return path if os.path.exists(path) else TEMPLATE


def _stamp(name):
    """Return (path, mtime) of the analysis.py of campaign `name`."""
    path = source(name)
    try:
        return path, os.path.getmtime(path)
    except OSError:
        return path, None


def module(name):
    """Return the loaded analysis module of campaign `name`, reloaded when its file changes.

    On error, the previous module is kept, or the template if there is none.
    """
    path, mtime = _stamp(name)
    entry = _loaded.setdefault(path, {})
    if entry.get("module") is None or entry.get("mtime") != mtime:
        entry["mtime"] = mtime
        try:
            spec = importlib.util.spec_from_file_location("canop_campaign_analysis", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            entry["module"] = mod
        except Exception as err:
            text = tr("Erreur dans %s : %s: %s") % (path, type(err).__name__, err)
            if entry.get("reported") != (mtime, text):
                entry["reported"] = (mtime, text)
                app.notify(text, "error")
            if entry.get("module") is None:
                spec = importlib.util.spec_from_file_location("canop_campaign_analysis_template", TEMPLATE)
                entry["module"] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(entry["module"])
    return entry["module"]


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def _number(value):
    """Return a metric or parameter as a finite float (the last value of a list), or None."""
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def collect(name):
    """Return (parameter names, metric names, rows) of campaign `name`, one row per run."""
    info = app.canop_campaign.summary(name)
    params, metrics = [], []
    for r in info["runs"]:
        for k in r["params"]:
            if k not in params:
                params.append(k)
        for k in (r["metrics"] or {}):
            if k not in metrics:
                metrics.append(k)
    if any(r.get("elapsed_s") is not None for r in info["runs"]):
        metrics.append("elapsed_s")
    rows = []
    for r in info["runs"]:
        values = dict(r["metrics"] or {})
        values["elapsed_s"] = r.get("elapsed_s")
        rows.append({"id": r.get("job_id") or r["id"], "state": r["state"], "params": r["params"],
                     "metrics": {k: _number(values.get(k)) for k in metrics}})
    return params, metrics, rows


def refresh():
    """Reload the runs of the campaign shown, update the choices of x and y, and redraw."""
    state = app.state
    name = state.camp_name
    state.an_source = source(name)
    if not name:
        state.an_plot, state.an_result = None, None
        state.an_info = tr("Choisissez une campagne.")
        return
    try:
        params, metrics, rows = collect(name)
    except Exception as err:
        state.an_info = tr("Campagne %s : %s: %s") % (name, type(err).__name__, err)
        return
    state.an_params, state.an_metrics = params, metrics
    if state.an_x not in params:
        state.an_x = params[0] if params else None
    if state.an_y not in metrics:
        preferred = [m for m in metrics if m not in ("n_outputs", "t_final", "mcups", "elapsed_s")]
        state.an_y = (preferred or metrics or [None])[0]
    done = sum(1 for r in rows if any(v is not None for k, v in r["metrics"].items() if k != "elapsed_s"))
    state.an_info = tr("%s : %d run(s), %d avec des métriques") % (name, len(rows), done)
    _redraw(rows)


def refresh_language():
    """Information line and graph in the language just chosen (called by canop_app.refresh_language).

    Only while the Analyse tab is shown: showing it refreshes them anyway.
    """
    if app is not None and app.state.main_tab == "analysis":
        refresh()


def _on_campaign():
    """Refresh when the campaign shown changes, if the Analyse tab is shown."""
    if app.state.main_tab == "analysis":
        refresh()


def _on_tab(main_tab, **_):
    """Refresh when the Analyse tab is shown."""
    if main_tab == "analysis":
        refresh()


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------


def _points(rows):
    """Points (x, y, run id) of the graph, sorted by x: the full id of the signac job (workspace/<id>/)."""
    state = app.state
    pts = []
    for r in rows:
        x, y = _number(r["params"].get(state.an_x)), r["metrics"].get(state.an_y)
        if x is not None and y is not None:
            pts.append((x, y, r["id"]))
    return sorted(pts)


def _redraw(rows=None):
    """Run the campaign's analyse() on the points and redraw the graph."""
    state = app.state
    name = state.camp_name
    if rows is None:
        try:
            _, _, rows = collect(name) if name else ([], [], [])
        except Exception:
            rows = []
    pts = _points(rows)
    mod = module(name)
    try:
        state.an_result = mod.analyse(pts, state.an_x, state.an_y)
    except Exception as err:
        state.an_result = None
        app.notify(tr("analysis.py, analyse : %s: %s") % (type(err).__name__, err), "error")
    state.an_plot = _plot(pts, mod) if pts else None


def _plot(pts, mod):
    """Draw the graph with matplotlib, with the campaign's draw(); return it as a PNG data URL."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state = app.state
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=100)
    ax.plot(xs, ys, "o-", color="#1f77b4")
    for x, y, rid in pts:
        ax.annotate(rid[:8], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#555")
    try:
        mod.draw(ax, pts, state.an_result, state.an_x, state.an_y)
    except Exception as err:
        app.notify(tr("analysis.py, draw : %s: %s") % (type(err).__name__, err), "error")
    if state.an_logx and min(xs) > 0:
        ax.set_xscale("log")
    if state.an_logy and min(ys) > 0:
        ax.set_yscale("log")
    ax.set_xlabel(state.an_x or "")
    ax.set_ylabel(state.an_y or "")
    ax.set_title(tr("%s : %s en fonction de %s") % (state.camp_name, state.an_y, state.an_x), fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------
# updates: new metrics while the tab is shown, interface rebuilt when the
# campaign shown or its analysis.py changes
# --------------------------------------------------------------------------


async def _watch(token):
    """Rebuild the interface when the analysis.py shown changes; refresh every 10 s while the tab is shown."""
    n = 0
    while _token["value"] == token:
        await asyncio.sleep(1.0)
        n += 1
        try:
            stamp = _stamp(app.state.camp_name)
            with app.state:
                if _ui["stamp"] is not None and stamp != _ui["stamp"]:
                    app.build_ui()  # panel of the campaign's analysis.py
                    refresh()
                elif app.state.main_tab == "analysis" and n % 10 == 0:
                    refresh()
        except Exception:
            pass


_token = {"value": 0}


def start_watch():
    """Start the watcher; a reload or a new bind of this module replaces it."""
    token = getattr(app, "_canop_analysis_watch", 0) + 1
    app._canop_analysis_watch = token
    _token["value"] = token
    try:
        asyncio.get_running_loop().create_task(_watch(token))
    except RuntimeError:  # studio starting: no event loop yet
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_watch(token)))


# --------------------------------------------------------------------------
# interface
# --------------------------------------------------------------------------


def analysis_tab():
    """Build the Analyse tab, with the panel of the campaign's analysis.py."""
    v3, html, ctrl = app.v3, app.html, app.ctrl
    name = app.state.camp_name if "camp_name" in app.state else ""
    mod = module(name)
    _ui["stamp"] = _stamp(name)
    with v3.VContainer(fluid=True, classes="pa-3 d-flex flex-column", style="height: 100%"):
        with html.Div(classes="d-flex align-center ga-3 mb-2 flex-wrap"):
            v3.VSelect(v_model=("camp_name",), items=("camp_names",), label=tr("Campagne"), density="compact",
                       hide_details=True, style="max-width: 260px", no_data_text=tr("aucune campagne"))
            v3.VSelect(v_model=("an_x",), items=("an_params",), label=tr("Paramètre (x)"), density="compact",
                       hide_details=True, style="max-width: 220px")
            v3.VSelect(v_model=("an_y",), items=("an_metrics",), label=tr("Métrique (y)"), density="compact",
                       hide_details=True, style="max-width: 240px")
            v3.VCheckbox(v_model=("an_logx",), label="log x", density="compact", hide_details=True)
            v3.VCheckbox(v_model=("an_logy",), label="log y", density="compact", hide_details=True)
            v3.VBtn(icon="mdi-refresh", click=ctrl.an_refresh, size="small", variant="text",
                    title=tr("Rafraîchir"))
        html.Div("{{ an_info }}", classes="text-caption mb-2")
        with html.Div(classes="d-flex ga-3", style="flex: 1 1 auto; min-height: 0"):
            with v3.VCard(variant="outlined", classes="pa-2 scroll-pane", style="flex: 1 1 55%; min-width: 0"):
                html.Img(v_if="an_plot", src=("an_plot",), style="max-width: 100%")
                html.Div(tr("Pas encore de métriques à tracer (runs terminés de la campagne, calculées par "
                            "« python project.py run -o metrics »)."), v_if="!an_plot",
                         classes="text-caption text-medium-emphasis pa-2")
            with v3.VCard(variant="outlined", classes="pa-2 scroll-pane", style="flex: 1 1 45%; min-width: 0"):
                try:
                    mod.panel(app)
                except Exception as err:
                    html.Div(tr("analysis.py, panel : %s: %s") % (type(err).__name__, err), classes="text-error")
        html.Div(tr("Analyse : {{ an_source }}"), classes="text-caption mt-1 text-truncate")
