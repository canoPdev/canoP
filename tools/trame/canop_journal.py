# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Journal tab of canoP studio: the whole log of a run or of the build, followed live, with a search.

Build logs: <build>/canoP_build.log is rewritten by each build and removed with the build
directory, so the log of each finished build is copied to
<config>/build_logs/<date>_<model>_<result>.log (the last MAX_BUILD_LOGS are kept); the Compilation
view chooses between the current log and those copies.

The whole file is sent to the page once (when the tab is shown, when the log shown changes, after a
reload of the interface), then only what is appended, through a small JavaScript call: the log is
never sent again as a whole while the run goes on. The search runs on the server and returns the
matching lines, with their context on click.

The running studio reloads this file as soon as it is saved (the interface is rebuilt through the
open connection).
"""

import asyncio
import os
import re
import shutil
import time

from canop_i18n import tr

app = None  # the canop_app module, set by bind()

DEFAULTS = {"jr_source": "run", "jr_path": "", "jr_title": "", "jr_size": "", "jr_follow": True,
            "jr_search": "", "jr_regex": False, "jr_matches": [], "jr_nmatch": 0, "jr_context": None,
            "jr_error": "", "jr_run_path": "", "jr_run_title": "", "jr_build_logs": []}
MAX_BUILD_LOGS = 100
MAX_MATCHES = 2000
CONTEXT = 25

_sent = {"path": None, "offset": 0, "full": True, "mounted": False}
_js = {"eval": None}


def bind(application):
    """Attach this module to the studio (the canop_app module): state defaults, handlers, watcher."""
    global app
    app = application
    for key, value in DEFAULTS.items():
        if key not in app.state:
            app.state[key] = value
    app.ctrl.journal_show = show
    app.ctrl.journal_set_run = set_run_log
    app.ctrl.journal_context = context
    app.ctrl.journal_mounted = _mounted  # the log box of the page has just been created: send it all
    # register each handler once: they call the current code of this module, even after a reload
    done = app.__dict__.setdefault("_canop_journal_registered", set())
    if getattr(app, "_canop_journal_handlers", False):  # handlers registered by an earlier version of this module
        done.update({"search", "source", "tab", "client"})
    handlers = {
        "search": lambda: app.state.change("jr_search", "jr_regex")(lambda **kw: _on_search(**kw)),
        "source": lambda: app.state.change("jr_source")(lambda **kw: _on_source(**kw)),
        "tab": lambda: app.state.change("main_tab")(lambda **kw: _on_tab(**kw)),
        "client": lambda: app.ctrl.add("on_client_connected")(lambda **kw: _resend()),
        "path": lambda: app.state.change("jr_path")(lambda **kw: _on_search()),
    }
    for name, register in handlers.items():
        if name not in done:
            register()
            done.add(name)
    archive_current_build_log()
    list_build_logs()
    _resend()
    start_watch()


def _resend():
    """Send the whole log at the next push."""
    _sent["full"] = True


def _mounted(*_):
    """The log box of the page was created: send it the whole log."""
    _sent["mounted"] = True
    _sent["full"] = True


# --------------------------------------------------------------------------
# what is shown
# --------------------------------------------------------------------------


def build_log():
    """Path of the current build log."""
    return os.path.join(app.current_settings().build, app.core.BUILD_LOG)


def archive_dir():
    """Directory of the archived build logs."""
    return os.path.join(app.CONFIG_DIR, "build_logs")


def archive_build_log(result, started=None):
    """Copy the current build log to the archive; return its path, or None if there is no log."""
    src = build_log()
    if not os.path.isfile(src):
        return None
    stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(started or os.path.getmtime(src)))
    dst = os.path.join(archive_dir(), "%s_%s_%s.log" % (stamp, app.current_settings().exe_name, result))
    if os.path.exists(dst):
        return dst
    os.makedirs(archive_dir(), exist_ok=True)
    shutil.copy2(src, dst)
    for old in sorted(os.listdir(archive_dir()))[:-MAX_BUILD_LOGS]:
        try:
            os.remove(os.path.join(archive_dir(), old))
        except OSError:
            pass
    return dst


def archive_current_build_log():
    """At start, archive the log of the last build unless it is running or already archived."""
    src = build_log()
    if not os.path.isfile(src):
        return
    job = app.driver.jobs.get("build")
    if job is not None and job.active:
        return
    size = os.path.getsize(src)
    for name in os.listdir(archive_dir()) if os.path.isdir(archive_dir()) else []:
        try:
            if os.path.getsize(os.path.join(archive_dir(), name)) == size and \
                    abs(os.path.getmtime(os.path.join(archive_dir(), name)) - os.path.getmtime(src)) < 1:
                return  # already there (copy2 keeps the date)
        except OSError:
            pass
    with open(src, encoding="utf-8", errors="replace") as fd:
        text = fd.read()[-2000:]
    result = "failed" if re.search(r"\berror\b|Error [0-9]", text) else "finished"
    archive_build_log(result)


def list_build_logs():
    """List the build logs in state.jr_build_logs: the current one, then the archived ones, newest first."""
    state = app.state
    items = [{"title": tr("compilation en cours ou dernière (%s)") % app.core.BUILD_LOG, "value": build_log()}]
    # the result in the file name (finished, failed, cancelled) is the state of the build job: shown translated
    results = {"finished": tr("réussie"), "failed": tr("échouée"), "cancelled": tr("annulée")}
    if os.path.isdir(archive_dir()):
        for name in sorted(os.listdir(archive_dir()), reverse=True):
            parts = name[:-4].split("_")
            if len(parts) >= 4:
                title = "%s %s:%s — %s — %s" % (parts[0], parts[1][:2], parts[1][2:4], "_".join(parts[2:-1]),
                                                 results.get(parts[-1], parts[-1]))
            else:
                title = name
            items.append({"title": title, "value": os.path.join(archive_dir(), name)})
    state.jr_build_logs = items


_build_seen = {"job": None, "state": None}


def _watch_build():
    """Archive the build log when a build ends."""
    job = app.driver.jobs.get("build")
    if job is None:
        return
    st = job.state
    if _build_seen["job"] is job and _build_seen["state"] in ("running", "pending") and \
            st not in ("running", "pending"):
        archive_build_log(st, job.started)
        list_build_logs()
    _build_seen.update(job=job, state=st)


def show(path, title=""):
    """Show the log `path` (a run's canoP.log) in the Journal tab."""
    set_run_log(path, title)
    app.state.jr_source = "run"
    app.state.main_tab = "logs"


def set_run_log(path, title=""):
    """Set the run whose log the Journal shows (the run of the editor); path "" for no run.

    The Journal stays on the build log if that is what it shows.
    """
    state = app.state
    state.jr_run_path = path
    state.jr_run_title = title or (os.path.dirname(path) if path else "")
    if state.jr_source == "run" and state.jr_path != path:
        state.jr_path, state.jr_title = path, state.jr_run_title
        state.jr_context = None
        _resend()
        _on_search()


def _on_source(jr_source, **_):
    """Switch the Journal between the run log and the build logs."""
    state = app.state
    if jr_source == "build":
        state.jr_run_path, state.jr_run_title = state.jr_path, state.jr_title
        list_build_logs()
        state.jr_path, state.jr_title = build_log(), tr("compilation")
    else:
        state.jr_path, state.jr_title = state.jr_run_path, state.jr_run_title
    state.jr_context = None
    _resend()
    _on_search()


def _on_tab(main_tab, **_):
    # nothing to resend: once created, the log box stays in the page (hidden) and
    # keeps receiving what is appended; it asks for everything when it is (re)created
    pass


# --------------------------------------------------------------------------
# search
# --------------------------------------------------------------------------


def _matcher():
    """Return a function that tells whether a line matches the search, or None without a search."""
    state = app.state
    text = state.jr_search or ""
    if not text:
        return None
    if state.jr_regex:
        try:
            rx = re.compile(text, re.IGNORECASE)
        except re.error as err:
            state.jr_error = tr("expression invalide : %s") % err
            return None
        return rx.search
    low = text.lower()
    return lambda line: low in line.lower()


def _on_search(**_):
    """Search the log shown; the matching lines go to state.jr_matches (at most MAX_MATCHES)."""
    state = app.state
    state.jr_error = ""
    state.jr_context = None
    match = _matcher()
    if match is None or not state.jr_path:
        state.jr_matches, state.jr_nmatch = [], 0
        return
    found, n = [], 0
    try:
        with open(state.jr_path, encoding="utf-8", errors="replace") as fd:
            for number, line in enumerate(fd, 1):
                if match(line):
                    n += 1
                    if len(found) < MAX_MATCHES:
                        found.append({"n": number, "text": line.rstrip("\n")})
    except OSError as err:
        state.jr_error = str(err)
    state.jr_matches, state.jr_nmatch = found, n


def context(number):
    """Show the lines around line `number` of the log shown (state.jr_context)."""
    state = app.state
    lo, hi = max(1, int(number) - CONTEXT), int(number) + CONTEXT
    lines = []
    try:
        with open(state.jr_path, encoding="utf-8", errors="replace") as fd:
            for n, line in enumerate(fd, 1):
                if n > hi:
                    break
                if n >= lo:
                    lines.append({"n": n, "text": line.rstrip("\n"), "hit": n == int(number)})
    except OSError:
        pass
    state.jr_context = {"line": int(number), "lines": lines}


# --------------------------------------------------------------------------
# sending the log to the page
# --------------------------------------------------------------------------


def _human(size):
    """Size in bytes as text, in the units of the language (o, ko, Mo, Go in French)."""
    for fmt in (tr("%.0f o"), tr("%.1f ko"), tr("%.1f Mo")):
        if size < 1024:
            return fmt % size
        size /= 1024.0
    return tr("%.1f Go") % size


def _push():
    """Send to the page what it does not have yet."""
    state, js = app.state, _js["eval"]
    if js is None or not _sent["mounted"]:
        return  # no log box in the page yet: everything is sent when it appears
    path = state.jr_path or ""
    try:
        size = os.path.getsize(path) if path else 0
    except OSError:
        size = 0
    full = _sent["full"] or path != _sent["path"] or size < _sent["offset"]
    start = 0 if full else _sent["offset"]
    if not full and size == start:
        return
    text = ""
    if path and size > start:
        try:
            with open(path, "rb") as fd:
                fd.seek(start)
                text = fd.read(size - start).decode(errors="replace")
        except OSError:
            text = ""
    if full and not text:
        text = tr("(pas de journal)") if not path else tr("(journal vide ou introuvable : %s)") % path
    js.exec({"reset": full, "text": text, "follow": bool(state.jr_follow)})
    _sent.update(path=path, offset=size, full=False)
    state.jr_size = _human(size) if size else ""
    if not full and state.jr_search:
        _on_search()  # new lines may match


async def _watch(token):
    """Every second, archive the log of a finished build and send the new lines of the log shown."""
    while _token["value"] == token:
        await asyncio.sleep(1.0)
        try:
            with app.state:
                _watch_build()
                _push()
        except Exception:
            pass


_token = {"value": 0}


def start_watch():
    """Start the watcher; a reload or a new bind of this module replaces it."""
    token = getattr(app, "_canop_journal_watch", 0) + 1
    app._canop_journal_watch = token
    _token["value"] = token
    try:
        asyncio.get_running_loop().create_task(_watch(token))
    except RuntimeError:  # studio starting: no event loop yet
        app.ctrl.add("on_server_ready")(lambda **_: asyncio.ensure_future(_watch(token)))


def refresh_language():
    """Texts of the state in the language just chosen (called by canop_app.refresh_language).

    The menu of the build logs, the title of the build log and the error of the search are recomputed;
    the log itself and its size are sent again by the rebuilt interface.
    """
    if app is None:
        return
    state = app.state
    list_build_logs()
    if state.jr_source == "build":  # title of every build log, current or archived (_on_source)
        state.jr_title = tr("compilation")
    if state.jr_error:
        _on_search()


# --------------------------------------------------------------------------
# interface
# --------------------------------------------------------------------------

# template expressions only see a few globals: the page is reached with trame's utils.get('document')
APPEND_JS = (  # a function: Vue calls it with the data sent by the server
    # the log is split into blocks of 1000 lines with content-visibility: auto, so that the browser lays out
    # only the blocks on screen (a log of several MB in a single text takes more than a second to show again)
    "(ev) => { const doc = utils.get('document'); const el = doc.getElementById('canop-journal');"
    " if (!el || !ev) return; if (ev.reset) el.textContent = ''; let text = ev.text; const N = 1000;"
    " while (text.length) {"
    "  let last = el.lastElementChild;"
    "  if (!last || last.jrLines >= N) { last = doc.createElement('div'); last.jrLines = 0;"
    "   last.style.contentVisibility = 'auto'; last.style.containIntrinsicSize = 'auto 15000px';"
    "   el.appendChild(last); }"
    "  let need = N - last.jrLines, pos = 0;"
    "  while (need > 0) { const i = text.indexOf('\\n', pos); if (i < 0) break; pos = i + 1; need--; }"
    "  const take = need > 0 ? text.length : pos; const part = text.slice(0, take);"
    "  last.append(part); last.jrLines += (part.match(/\\n/g) || []).length; text = text.slice(take); }"
    " if (ev.follow) { const box = el.parentElement; box.scrollTop = box.scrollHeight; } }"
)


def logs_tab():
    """Build the Journal tab."""
    v3, html, ctrl, client = app.v3, app.html, app.ctrl, app.client
    _js["eval"] = client.JSEval(exec=APPEND_JS)
    _sent["mounted"] = False  # interface rebuilt: its log box asks for the whole log when it appears
    with v3.VContainer(fluid=True, classes="pa-3 d-flex flex-column", style="height: 100%"):
        with html.Div(classes="d-flex align-center ga-3 mb-2"):
            with v3.VBtnToggle(v_model=("jr_source",), mandatory=True, density="compact", variant="outlined",
                               divided=True):
                v3.VBtn(tr("Simulation"), value="run", size="small")
                v3.VBtn(tr("Compilation"), value="build", size="small")
            v3.VSelect(v_if="jr_source === 'build'", v_model=("jr_path",), items=("jr_build_logs",),
                       label=tr("Compilation"), density="compact", hide_details=True, style="max-width: 420px",
                       update_modelValue="jr_context = null")
            v3.VTextField(v_model=("jr_search",), label=tr("Rechercher"), density="compact", hide_details=True,
                          prepend_inner_icon="mdi-magnify", clearable=True, style="max-width: 360px")
            v3.VCheckbox(v_model=("jr_regex",), label="regex", density="compact", hide_details=True)
            html.Span(tr("{{ jr_nmatch }} ligne(s){{ jr_nmatch > jr_matches.length ? ' (' + jr_matches.length "
                         "+ ' affichées)' : '' }}"), v_if="jr_search", classes="text-caption")
            html.Span("{{ jr_error }}", v_if="jr_error", classes="text-caption text-error")
            v3.VSpacer()
            v3.VCheckbox(v_model=("jr_follow",), label=tr("Suivre la fin"), density="compact", hide_details=True)
        # whole log (kept in the page, even while a search is shown)
        with v3.VCard(variant="outlined", classes="journal-box", v_show="!jr_search",
                      style="flex: 1 1 auto; min-height: 0"):
            html.Pre(id="canop-journal", classes="log-text")
        # search results and context
        # v_if, not v_show: the !important display of d-flex would keep it visible
        with html.Div(v_if="jr_search", classes="d-flex ga-3", style="flex: 1 1 auto; min-height: 0"):
            with v3.VCard(variant="outlined", classes="scroll-pane", style="flex: 1 1 50%; min-width: 0"):
                with html.Div(v_for="m in jr_matches", key="m.n", click=(ctrl.journal_context, "[m.n]"),
                              classes="mono text-caption px-2",
                              style=("jr_context && jr_context.line === m.n ? 'cursor: pointer; background: "
                                     "rgba(var(--v-theme-primary), 0.15); white-space: pre-wrap' : "
                                     "'cursor: pointer; white-space: pre-wrap'",)):
                    html.Span("{{ m.n }}  ", classes="text-medium-emphasis")
                    html.Span("{{ m.text }}")
            with v3.VCard(variant="outlined", classes="journal-box", style="flex: 1 1 50%; min-width: 0"):
                html.Div(tr("Cliquez une ligne pour voir son contexte."), v_if="!jr_context",
                         classes="text-caption pa-2", style="color: #aaa")
                with html.Div(v_if="jr_context", classes="pa-2"):
                    with html.Div(v_for="l in jr_context.lines", key="l.n", classes="mono text-caption",
                                  style=("l.hit ? 'background: rgba(255, 200, 0, 0.25); color: #fff; "
                                         "white-space: pre-wrap' : 'color: #ddd; white-space: pre-wrap'",)):
                        html.Span("{{ l.n }}  ", style="color: #888")
                        html.Span("{{ l.text }}")
        html.Div("{{ jr_title }}{{ jr_size ? ' — ' + jr_size : '' }}{{ jr_path ? ' — ' + jr_path : '' }}",
                 classes="text-caption mt-1 text-truncate")
        # the content of the tab only exists in the page while it is shown: what was sent before is lost,
        # so ask for the whole log when it appears (after the log box above)
        # (type "emit": otherwise the monitor only logs the events)
        client.LifeCycleMonitor(type="emit", events=("['mounted']",), mounted=(ctrl.journal_mounted,))
