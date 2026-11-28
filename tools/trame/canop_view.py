# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Visualisation of canoP studio, local to each run.

Each run directory holds its own copies of
    canoP_view.py    interface of the Visualisation tab and overlays
    canoP_fields.py  derived fields
made from the templates in tools/trame/run_view/ the first time the run is shown. Editing a template
does not change the runs that already have their copies. Before the run directory exists, the
templates are used.

This module loads the files of the run shown, watches them and the run, and rebuilds the interface
or redraws the view when they change, without restarting the studio or reconnecting the page. A
file that raises an error is reported and its previous version is kept.

The studio reloads this module when it changes (canop_app.reload_fields).
"""

import asyncio
import importlib.util
import os
import shutil

from canop_i18n import tr

app = None  # the canop_app module, set by bind()

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_view")
VIEW_FILE = "canoP_view.py"
FIELDS_FILE = "canoP_fields.py"

# loaded modules: {file name: {"path", "mtime", "module", "reported"}}
_loaded = {VIEW_FILE: {}, FIELDS_FILE: {}}


def bind(application):
    """Attach this module to the studio (the canop_app module) and start watching the run shown."""
    global app
    app = application
    for key, value in PLAYER_DEFAULTS.items():
        if key not in app.state:
            app.state[key] = value
    if not getattr(app, "_canop_player_handlers", False):  # registered once: they call the current code
        app._canop_player_handlers = True
        app.state.change("anim_playing")(lambda **kw: _on_anim_playing(**kw))
        app.state.change("follow")(lambda **kw: _on_follow(**kw))
    start_watch()


# --------------------------------------------------------------------------
# animation of the time steps (button of the time bar of the run's view)
# --------------------------------------------------------------------------

PLAYER_DEFAULTS = {"anim_playing": False, "anim_fps": 8}


def _on_anim_playing(anim_playing, **_):
    """Stop following the run when the animation starts.

    Following jumps to the last output, the animation walks through all of them: they are exclusive.
    """
    if anim_playing and app.state.follow:
        app.state.follow = False


def _on_follow(follow, **_):
    """Stop the animation when following the run starts."""
    if follow and app.state.anim_playing:
        app.state.anim_playing = False


async def _play(token):
    """Advance one time step every 1/anim_fps s while anim_playing is set.

    At the last output, wait for new outputs while the run goes on, else start again from the first.
    """
    loop = asyncio.get_running_loop()
    while _token["value"] == token:
        state = app.state
        if state.playing:  # stepped by the ticker of canop_app: this player replaces it
            with state:
                state.playing = False
        if not state.anim_playing or not state.time_values or len(state.time_values) < 2:
            await asyncio.sleep(0.1)
            continue
        start = loop.time()
        n = len(state.time_values)
        nxt = int(state.time_index) + 1
        with state:
            if nxt >= n:
                if app.driver.busy("run"):
                    app.load_results(go_last=False, quiet=True)  # new outputs?
                    nxt = int(state.time_index) + 1
                    if nxt >= len(state.time_values or []):
                        nxt = None  # wait
                else:
                    nxt = 0
            if nxt is not None:
                state.time_index = nxt  # redrawn by the time_index handler
        try:
            await app.server.network_completion  # do not queue frames faster than they are sent
        except Exception:
            pass
        fps = min(max(float(state.anim_fps or 8), 1.0), 30.0)
        wait = 0.5 if nxt is None else 1.0 / fps - (loop.time() - start)
        await asyncio.sleep(max(wait, 0.0))


def run_dir():
    """Directory of the run shown, or None if it does not exist yet."""
    viewed = getattr(app, "viewed_run_dir", None)  # run chosen in the Runs tab, else the editor's
    path = viewed() if viewed else app.current_settings().run_directory(app.run_name())
    return path if os.path.isdir(path) else None


def source(name):
    """Path of the run's copy of file `name`, made from the template if missing.

    The template itself is returned when the run directory does not exist yet.
    """
    template = os.path.join(TEMPLATE_DIR, name)
    folder = run_dir()
    if folder is None:
        return template
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        try:
            shutil.copyfile(template, path)
        except OSError:
            return template
    return path


def _report(name, text):
    """Notify the error `text` of file `name`, once per version of the file."""
    entry = _loaded[name]
    key = (entry.get("path"), entry.get("mtime"), text)
    if entry.get("reported") != key:
        entry["reported"] = key
        app.notify(text, "error")


def module(name):
    """Return the loaded module of file `name` for the run shown.

    It is reloaded when the file or the run changes. On error, the previous module is kept, or the
    template if there is none.
    """
    entry = _loaded[name]
    path = source(name)
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        mtime = None
    if (path, mtime) != (entry.get("path"), entry.get("mtime")) or entry.get("module") is None:
        previous = entry.get("module")
        entry.update(path=path, mtime=mtime)
        try:
            spec = importlib.util.spec_from_file_location("canop_run_" + name[:-3].lower(), path)
            mod = importlib.util.module_from_spec(spec)
            mod.app = app
            spec.loader.exec_module(mod)
            mod.app = app
            entry["module"] = mod
        except Exception as err:
            _report(name, tr("Erreur dans %s : %s: %s") % (path, type(err).__name__, err))
            if previous is None:  # nothing to keep: the template
                spec = importlib.util.spec_from_file_location("canop_run_template",
                                                              os.path.join(TEMPLATE_DIR, name))
                previous = importlib.util.module_from_spec(spec)
                previous.app = app
                spec.loader.exec_module(previous)
            entry["module"] = previous
    return entry["module"]


# --------------------------------------------------------------------------
# interface used by canop_app and canop_assistant
# --------------------------------------------------------------------------


def __getattr__(name):
    """DEFAULTS, SAVED_KEYS and REDRAW_KEYS of the view module of the run shown."""
    if name in ("DEFAULTS", "SAVED_KEYS", "REDRAW_KEYS"):
        return getattr(module(VIEW_FILE), name)
    raise AttributeError(name)


_ui = {"stamp": None}  # (path, mtime) of the run view the interface was built with


def view_tab():
    """Build the Visualisation tab with the view module of the run shown."""
    mod = module(VIEW_FILE)
    _ui["stamp"] = _loaded_stamp(VIEW_FILE)
    mod.view_tab()


def update_overlays(data):
    """Recompute the overlays of the run's view for the dataset `data`; an error is reported."""
    try:
        module(VIEW_FILE).update_overlays(data)
    except Exception as err:
        _report(VIEW_FILE, tr("Erreur dans %s : %s: %s") % (_loaded[VIEW_FILE].get("path"),
                                                            type(err).__name__, err))


def draw_overlays_mpl(ax, dims):
    """Draw the overlays of the run's view on a matplotlib image."""
    module(VIEW_FILE).draw_overlays_mpl(ax, dims)


def derived_fields(f):
    """Derived fields of the run shown, from its cell fields `f`; {} on error (reported)."""
    try:
        return module(FIELDS_FILE).derived_fields(f) or {}
    except Exception as err:
        _report(FIELDS_FILE, tr("Erreur dans %s : %s: %s") % (_loaded[FIELDS_FILE].get("path"),
                                                              type(err).__name__, err))
        return {}


# --------------------------------------------------------------------------
# watch the run shown and its files
# --------------------------------------------------------------------------


def _stamp(name):
    """Return (path, mtime) of the current source of file `name`."""
    path = source(name)
    try:
        return path, os.stat(path).st_mtime
    except OSError:
        return path, None


def _loaded_stamp(name):
    """Return (path, mtime) of the loaded version of file `name`."""
    entry = _loaded[name]
    return entry.get("path"), entry.get("mtime")


async def _watch(token):
    """Reload the view or the fields when the files of the run shown change.

    The files are compared with the versions actually loaded, not with a first look at them, which
    could miss a change made in between.
    """
    while _token["value"] == token:
        await asyncio.sleep(1.0)
        try:
            view_now, fields_now = _stamp(VIEW_FILE), _stamp(FIELDS_FILE)
        except Exception:
            continue
        view_loaded, fields_loaded = _ui["stamp"] or (None, None), _loaded_stamp(FIELDS_FILE)
        # compare with the view the interface was built with: update_overlays may already have loaded the
        # view module of another run shown without the interface being rebuilt
        view_changed = view_loaded[0] is not None and view_now != view_loaded
        fields_changed = fields_loaded[0] is not None and fields_now != fields_loaded
        if not (view_changed or fields_changed):
            continue
        new_run = (view_changed and view_now[0] != view_loaded[0]) or \
                  (fields_changed and fields_now[0] != fields_loaded[0])
        try:
            with app.state:
                if view_changed:
                    app.setup_view_module()  # loads the view, the defaults and handlers of its keys
                    app.build_ui()  # pushed through the open connection
                else:
                    module(FIELDS_FILE)  # loads the fields
                app.results.data_key = None  # recompute the fields
                if app.results.reader is not None and app.state.has_data:
                    app.update_view()
                if not new_run:
                    app.notify(tr("Visualisation du run rechargée"), "success")
        except Exception as err:  # keep watching
            app.notify(tr("Rechargement de la visualisation impossible : %s: %s") % (type(err).__name__, err),
                       "error")


_token = {"value": 0}


def start_watch():
    """Start the watcher and the player; a reload or a new bind of this module replaces them."""
    token = getattr(app, "_canop_view_watch", 0) + 1
    app._canop_view_watch = token
    _token["value"] = token
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_watch(token))
        loop.create_task(_play(token))
    except RuntimeError:  # studio starting: no event loop yet
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_watch(token)))
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_play(token)))
