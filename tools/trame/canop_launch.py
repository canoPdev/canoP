# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Start, stop and locate canoP studio on this node.

Only the standard library is used: this module is fast to import and needs no virtual environment.
At start, the studio writes studio-<host>.json in its configuration directory (pid, ports,
addresses). This module is used by the MCP bridge of Claude Code (canop_mcp_bridge.py) and, through
`canop-studio --open | --stop | --status`, by the VS Code extension (tools/vscode).
"""

import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Settings, secrets and logs of the studio: <canoP>/.local/canop-studio when
# tools/install-code-server.sh created it, else the configuration directory of the account.
# CANOP_STUDIO_CONFIG overrides both.
LOCAL_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), ".local", "canop-studio")
CONFIG_DIR = os.environ.get("CANOP_STUDIO_CONFIG") or (
    LOCAL_DIR if os.path.isdir(LOCAL_DIR)
    else os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")), "canop-studio"))
HOST = socket.gethostname()
START_TIMEOUT = 120  # seconds, for the studio to load VTK and open its ports
# Directory of the server that VS Code Remote-SSH (or a fork of VS Code) runs on the node
_REMOTE_SERVER = re.compile(r"/\.(vscode-server|vscode-server-insiders|cursor-server|windsurf-server)/")


def vscode_server_program(path):
    """True when path is in the directory of the server that VS Code Remote-SSH (or a fork) runs on the node.

    That server is not code-server, though its launcher is also named code-server
    (~/.vscode-server/cli/servers/<version>/server/bin/code-server): it has no port proxy.
    """
    return bool(_REMOTE_SERVER.search(path))


def vscode_remote(pid=None):
    """True when the process runs under the server of VS Code Remote-SSH: the program of one of its ancestors
    is in ~/.vscode-server/ (or that of a fork of VS Code), as the node of the server and of its extension
    hosts. VS Code then forwards the ports of the node to the computer of the user: the studio opens at its
    direct address, without an ssh tunnel. Only the programs are read, not their arguments.
    """
    pid = os.getpid() if pid is None else pid
    for _ in range(64):
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as fd:
                program = fd.read().split(b"\0", 1)[0].decode(errors="replace")
            with open("/proc/%d/stat" % pid, encoding="utf-8") as fd:
                ppid = int(fd.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):  # no /proc (macOS), or the process is gone
            return False
        if vscode_server_program(program):
            return True
        if ppid <= 1:
            return False
        pid = ppid
    return False


def endpoint_file():
    """Path of the file where the studio of this node records its pid, ports and addresses."""
    return os.path.join(CONFIG_DIR, "studio-%s.json" % HOST)


def log_file():
    """Path of the studio log of this node (in $WORKDIR/.canop-studio for a per-account configuration)."""
    base = os.environ.get("WORKDIR")
    folder = CONFIG_DIR
    if CONFIG_DIR != LOCAL_DIR and base and os.path.isdir(base):
        folder = os.path.join(base, ".canop-studio")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "studio-%s.log" % HOST)


def _alive(pid):
    """Whether the process `pid` exists."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _listening(port):
    """Whether a server listens on `port` of localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _studio_process():
    """Return the endpoint info of a live studio process on this node, or None.

    The process may not listen yet: it is starting, or restarting in place after the update button
    or SIGUSR1 (same pid, ports closed for a few seconds).
    """
    try:
        with open(endpoint_file(), encoding="utf-8") as fd:
            info = json.load(fd)
    except (OSError, ValueError):
        return None
    if info.get("host") != HOST or not _alive(int(info.get("pid", 0))):
        return None
    return info


def endpoint():
    """Return the endpoint info of the studio of this node if it is ready to answer, else None."""
    info = _studio_process()
    if info is None or not info.get("mcp_port") or not _listening(info["mcp_port"]):
        return None
    return info


class _LaunchLock:
    """File lock that serialises the starts of the studio on this node.

    The MCP bridges of several Claude sessions and the VS Code extension may ask for a start at once.
    """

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
    """Return the last `n` lines of a text file, or "" if it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fd:
            return "".join(fd.readlines()[-n:])
    except OSError:
        return ""


class StudioError(Exception):
    pass


def ensure_studio():
    """Start the studio on this node unless it is running; return (endpoint info, started)."""
    with _LaunchLock():
        return _ensure_studio_locked()


def _ensure_studio_locked():
    """Body of ensure_studio, run under the launch lock."""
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
            # the studio outlives this call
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
    """Stop the studio of this node; return its pid, or None if none was running."""
    info = _studio_process()
    if info is None:
        return None
    pid = int(info["pid"])
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + 10  # let the port be freed before a restart
    while _alive(pid) and time.time() < deadline:
        time.sleep(0.2)
    return pid


def cli(command):
    """Run `canop-studio --open | --stop | --status` for the VS Code extension; print one JSON object."""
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
