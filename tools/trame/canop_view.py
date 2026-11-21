# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Visualisation of canoP studio, local to each run.

Each run directory holds its own copies of
    canoP_view.py    interface of the Visualisation tab and overlays
    canoP_fields.py  derived fields
made from the templates of tools/trame/run_view/ the first time the run is
shown (a new run starts from the templates; editing a template does not change
the runs that already have their copies). Before the run directory exists, the
templates are used.

This module loads the files of the run shown, watches them and the run, and
rebuilds the interface / redraws the view when they change: no restart of the
studio, no reconnection of the page. A file that raises is reported and the
previous version kept.

It is reloaded by the studio itself when it changes (canop_app.reload_fields).
"""

import asyncio
import importlib.util
import os
import shutil

app = None  # the canop_app module, set by bind()

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_view")
VIEW_FILE = "canoP_view.py"
FIELDS_FILE = "canoP_fields.py"

# loaded modules: {file name: {"path", "mtime", "module", "reported"}}
_loaded = {VIEW_FILE: {}, FIELDS_FILE: {}}


def bind(application):
    global app
    app = application
    for key, value in PLAYER_DEFAULTS.items():
        if key not in app.state:
            app.state[key] = value
    if not getattr(app, "_canop_player_handlers", False):  # once: they call the current code
        app._canop_player_handlers = True
        app.state.change("anim_playing")(lambda **kw: _on_anim_playing(**kw))
        app.state.change("follow")(lambda **kw: _on_follow(**kw))
    start_watch()


# --------------------------------------------------------------------------
# animation of the time steps (button of the time bar of the run's view)
# --------------------------------------------------------------------------

PLAYER_DEFAULTS = {"anim_playing": False, "anim_fps": 8}


def _on_anim_playing(anim_playing, **_):
    # playing and following the run are exclusive: the run follow jumps to
    # the last output, the animation walks through all of them
    if anim_playing and app.state.follow:
        app.state.follow = False


def _on_follow(follow, **_):
    if follow and app.state.anim_playing:
        app.state.anim_playing = False


async def _play(token):
    """Advance one time step every 1/anim_fps s while anim_playing. At the
    last output: wait for new ones while the run goes on, else start again."""
    loop = asyncio.get_running_loop()
    while _token["value"] == token:
        state = app.state
        if state.playing:  # old play key, still stepped by canop_app's ticker: the player replaces it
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
    """The run's copy of file `name` (made from the template if missing), or
    the template when the run directory does not exist yet."""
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
    entry = _loaded[name]
    key = (entry.get("path"), entry.get("mtime"), text)
    if entry.get("reported") != key:
        entry["reported"] = key
        app.notify(text, "error")


def module(name):
    """The loaded module of file `name` for the run shown (reloaded when the
    file or the run changes; on error, the previous module is kept)."""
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
            _report(name, "Erreur dans %s : %s: %s" % (path, type(err).__name__, err))
            if previous is None:  # nothing to keep: the template
                spec = importlib.util.spec_from_file_location("canop_run_template",
                                                              os.path.join(TEMPLATE_DIR, name))
                previous = importlib.util.module_from_spec(spec)
                previous.app = app
                spec.loader.exec_module(previous)
            entry["module"] = previous
    return entry["module"]


# --------------------------------------------------------------------------
# what canop_app and canop_assistant use
# --------------------------------------------------------------------------


def __getattr__(name):  # DEFAULTS, SAVED_KEYS, REDRAW_KEYS of the run's view
    if name in ("DEFAULTS", "SAVED_KEYS", "REDRAW_KEYS"):
        return getattr(module(VIEW_FILE), name)
    raise AttributeError(name)


_ui = {"stamp": None}  # (path, mtime) of the run view the interface was built with


def view_tab():
    mod = module(VIEW_FILE)
    _ui["stamp"] = _loaded_stamp(VIEW_FILE)
    mod.view_tab()


def update_overlays(data):
    try:
        module(VIEW_FILE).update_overlays(data)
    except Exception as err:
        _report(VIEW_FILE, "Erreur dans %s : %s: %s" % (_loaded[VIEW_FILE].get("path"), type(err).__name__, err))


def draw_overlays_mpl(ax, dims):
    module(VIEW_FILE).draw_overlays_mpl(ax, dims)


def derived_fields(f):
    try:
        return module(FIELDS_FILE).derived_fields(f) or {}
    except Exception as err:
        _report(FIELDS_FILE, "Erreur dans %s : %s: %s" % (_loaded[FIELDS_FILE].get("path"), type(err).__name__, err))
        return {}


# --------------------------------------------------------------------------
# watch the run shown and its files
# --------------------------------------------------------------------------


def _stamp(name):
    path = source(name)
    try:
        return path, os.stat(path).st_mtime
    except OSError:
        return path, None


def _loaded_stamp(name):
    entry = _loaded[name]
    return entry.get("path"), entry.get("mtime")


async def _watch(token):
    """Compare the files of the run shown with the versions actually loaded
    (not with a first look, which can miss a change made meanwhile)."""
    while _token["value"] == token:
        await asyncio.sleep(1.0)
        try:
            view_now, fields_now = _stamp(VIEW_FILE), _stamp(FIELDS_FILE)
        except Exception:
            continue
        view_loaded, fields_loaded = _ui["stamp"] or (None, None), _loaded_stamp(FIELDS_FILE)
        # compare with the view the interface was built with: the run's view module may already have been
        # loaded by update_overlays (new run shown) without the interface being rebuilt
        view_changed = view_loaded[0] is not None and view_now != view_loaded
        fields_changed = fields_loaded[0] is not None and fields_now != fields_loaded
        if not (view_changed or fields_changed):
            continue
        new_run = (view_changed and view_now[0] != view_loaded[0]) or \
                  (fields_changed and fields_now[0] != fields_loaded[0])
        try:
            with app.state:
                if view_changed:
                    app.setup_view_module()  # loads the new view; defaults and handlers of its keys
                    app.build_ui()  # pushed through the open connection
                else:
                    module(FIELDS_FILE)  # loads the new fields
                app.results.data_key = None  # recompute the fields
                if app.results.reader is not None and app.state.has_data:
                    app.update_view()
                if not new_run:
                    app.notify("Visualisation du run rechargée", "success")
        except Exception as err:  # keep watching
            app.notify("Rechargement de la visualisation impossible : %s: %s" % (type(err).__name__, err),
                       "error")


_token = {"value": 0}


def start_watch():
    """One watcher, replaced when this module is reloaded or bound again."""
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
