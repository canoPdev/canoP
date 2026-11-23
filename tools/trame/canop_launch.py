# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Start, stop and find canoP studio on this node, with the standard library
only (fast, no virtual environment needed).

The studio writes ~/.config/canop-studio/studio-<host>.json at start (ports,
addresses). Used by the MCP bridge of Claude Code (canop_mcp_bridge.py) and,
through `canop-studio --open | --stop | --status`, by the VS Code extension
(tools/vscode).
"""

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# settings, secrets and logs of the studio: in the clone when
# tools/install-code-server.sh created <canoP>/.local/canop-studio, else
# for the account (CANOP_STUDIO_CONFIG overrides both)
LOCAL_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), ".local", "canop-studio")
CONFIG_DIR = os.environ.get("CANOP_STUDIO_CONFIG") or (
    LOCAL_DIR if os.path.isdir(LOCAL_DIR)
    else os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")), "canop-studio"))
HOST = socket.gethostname()
START_TIMEOUT = 120  # seconds, for the studio to load VTK and open its ports


def endpoint_file():
    return os.path.join(CONFIG_DIR, "studio-%s.json" % HOST)


def log_file():
    base = os.environ.get("WORKDIR")
    folder = CONFIG_DIR
    if CONFIG_DIR != LOCAL_DIR and base and os.path.isdir(base):
        folder = os.path.join(base, ".canop-studio")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "studio-%s.log" % HOST)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _listening(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _studio_process():
    """Endpoint info of a live studio process of this node, even if it is not
    listening yet (starting, or restarting in place after the update button
    or SIGUSR1: same pid, ports closed for a few seconds), or None."""
    try:
        with open(endpoint_file(), encoding="utf-8") as fd:
            info = json.load(fd)
    except (OSError, ValueError):
        return None
    if info.get("host") != HOST or not _alive(int(info.get("pid", 0))):
        return None
    return info


def endpoint():
    """The studio running on this node and ready, or None."""
    info = _studio_process()
    if info is None or not info.get("mcp_port") or not _listening(info["mcp_port"]):
        return None
    return info


class _LaunchLock:
    """Serialises the starts of the studio of this node (the MCP bridges of
    several Claude sessions and the VS Code extension may ask at once)."""

    def __init__(self):
        self.fd = None

    def __enter__(self):
        os.makedirs(CONFIG_DIR, mode=0o700, exist_ok=True)
        self.fd = open(os.path.join(CONFIG_DIR, "launch-%s.lock" % HOST), "w", encoding="utf-8")
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        self.fd.close()


def _tail(path, n=30):
    try:
        with open(path, encoding="utf-8", errors="replace") as fd:
            return "".join(fd.readlines()[-n:])
    except OSError:
        return ""


class StudioError(Exception):
    pass


def ensure_studio():
    """Start the studio if needed; returns (endpoint info, started)."""
    with _LaunchLock():
        return _ensure_studio_locked()


def _ensure_studio_locked():
    info = endpoint()
    started = False
    if info is None and _studio_process() is not None:
        # starting or restarting in place: wait for it instead of starting another one
        deadline = time.time() + START_TIMEOUT
        while info is None and _studio_process() is not None and time.time() < deadline:
            time.sleep(1)
            info = endpoint()
        if info is not None:
            return info, False
    if info is None:
        log = log_file()
        with open(log, "ab") as out:
            # (the studio outlives this call)
            # pylint: disable-next=consider-using-with
            subprocess.Popen([os.path.join(HERE, "canop-studio")], stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, CANOP_STUDIO_LOG=log, PYTHONUNBUFFERED="1"),
                             cwd=os.path.dirname(os.path.dirname(HERE)))
        deadline = time.time() + START_TIMEOUT
        while info is None and time.time() < deadline:
            time.sleep(1)
            info = endpoint()
        if info is None:
            raise StudioError("canoP studio n'a pas démarré en %d s. Fin du journal %s :\n%s"
                              % (START_TIMEOUT, log, _tail(log)))
        started = True
    return info, started


def terminate_studio():
    """Stop the studio of this node; returns its pid, or None if none ran."""
    info = _studio_process()
    if info is None:
        return None
    pid = int(info["pid"])
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + 10  # free the port before a restart
    while _alive(pid) and time.time() < deadline:
        time.sleep(0.2)
    return pid


def cli(command):
    """canop-studio --open / --stop / --status, for the VS Code extension:
    one JSON object on stdout."""
    if command == "--open":
        try:
            info, started = ensure_studio()
        except StudioError as err:
            out = {"ok": False, "error": str(err)}
        else:
            out = {"ok": True, "started": started, **info}
    elif command == "--stop":
        out = {"ok": True, "stopped_pid": terminate_studio()}
    else:
        info = endpoint()
        out = {"ok": True, "running": info is not None, **(info or {})}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] not in (["--open"], ["--stop"], ["--status"]):
        sys.exit("usage: canop_launch.py --open | --stop | --status")
    sys.exit(cli(sys.argv[1]))
