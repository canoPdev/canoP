# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""MCP server on stdio that connects Claude Code to canoP studio.

Claude Code starts it from the .mcp.json file at the root of the canoP repository
(tools/trame/canop-studio --mcp-bridge). It finds the studio running on this node from the file the
studio writes at start (studio-<host>.json in its configuration directory: pid, ports, addresses) and
forwards every tool call to the MCP server of the studio, so the browser shows each change live. Two
tools of its own start and stop the studio: nothing has to be registered again when the studio
changes port, and the tools are listed even when the studio is not running.

The stdio side (JSON-RPC lines: initialize, tools/list, tools/call, ping) uses the standard library
only: Claude Code gives a server 30 s to answer initialize, and importing the mcp package can take
longer on a slow shared file system (thousands of files). The mcp client, needed only to forward
the calls to the studio, is imported in a background thread at start.
"""

import asyncio
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import canop_assistant as studio  # noqa: E402  (tool list only: no trame import)

from canop_launch import (CONFIG_DIR, HOST, StudioError, _studio_process, endpoint, ensure_studio,  # noqa: E402
                          terminate_studio, vscode_remote)

CALL_TIMEOUT = 2000  # seconds; wait_for_job may wait up to 1800
PROTOCOL_VERSION = "2025-06-18"  # answered when the client asks for none


def _addresses(info, remote=None):
    """Addresses of the studio, for the user: through code-server, then direct.

    The direct address opens through VS Code when Claude Code runs in a window of VS Code Remote-SSH
    (VS Code forwards the port), otherwise through an ssh tunnel.
    """
    remote = vscode_remote() if remote is None else remote
    lines = []
    if info.get("url_code_server") and not remote:
        lines.append("via code-server (à ouvrir dans VS Code : Ctrl+Shift+P > Simple Browser: Show) : "
                     + info["url_code_server"])
    if remote:
        lines.append("dans VS Code Remote-SSH : l'icône canoP de la barre d'activité ; ou l'onglet Ports, où VS Code "
                     "redirige le port %d vers un port de l'ordinateur qui peut différer (garder le chemin et la "
                     "clé) : %s" % (info["port"], info["url_direct"]))
    else:
        lines.append("en direct (tunnel ssh -L %d:localhost:%d %s) : %s"
                     % (info["port"], info["port"], HOST, info["url_direct"]))
    return lines


def _text(data, is_error=False):
    """Result of tools/call with a single text content."""
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, indent=1)
    return {"content": [{"type": "text", "text": data}], "isError": bool(is_error)}


def open_studio(args):
    """Tool open_studio: start the studio if needed and return its addresses."""
    try:
        info, started = ensure_studio()
    except StudioError as err:
        return _text(str(err), True)
    return _text({
        "status": "started" if started else "already running",
        "host": HOST,
        "pid": info["pid"],
        "open_in_browser": _addresses(info),
        "log": info.get("log"),
    })


def stop_studio(args):
    """Tool stop_studio: stop the studio of this node."""
    pid = terminate_studio()
    if pid is None:
        return _text("canoP studio ne tourne pas sur %s." % HOST)
    return _text("canoP studio (pid %d) arrêté. Les builds et runs déjà lancés continuent." % pid)


LOCAL_TOOLS = [
    ("open_studio",
     "Start canoP studio on this node if it is not running, and return the addresses where the user sees it: "
     "through code-server (they open it in VS Code with 'Simple Browser: Show'), and the direct one, either "
     "through VS Code Remote-SSH (the canoP icon of the activity bar, or the Ports panel: VS Code forwards the "
     "port to a local port that may differ) or through an ssh tunnel. Call it first when another tool reports "
     "that the studio is not running.",
     studio._obj(), open_studio),
    ("stop_studio", "Stop canoP studio on this node (builds and runs already started keep going).",
     studio._obj(), stop_studio),
]
_LOCAL = {name: fn for name, _, _, fn in LOCAL_TOOLS}


# --------------------------------------------------------------------------
# forward to the studio (mcp client, imported in the background)
# --------------------------------------------------------------------------

_client = {"modules": None, "error": None}
_client_ready = threading.Event()


def _import_client():
    """Import the mcp client and httpx2, in a background thread started at launch."""
    try:
        import httpx2
        from mcp.client import Client
        from mcp.client.streamable_http import streamable_http_client
        _client["modules"] = (httpx2, Client, streamable_http_client)
    except Exception as err:  # noqa: BLE001 (reported by the first forwarded call)
        _client["error"] = err
    finally:
        _client_ready.set()


def _content(item):
    """Content item of a tool result as JSON data."""
    if hasattr(item, "model_dump"):
        return item.model_dump(by_alias=True, exclude_none=True, mode="json")
    return item


async def forward(name, arguments):
    """Forward a tool call to the MCP server of the studio and return its result."""
    info = endpoint()
    deadline = time.time() + 90
    while info is None and _studio_process() is not None and time.time() < deadline:
        await asyncio.sleep(1)  # restarting in place (update button): wait for it
        info = endpoint()
    if info is None:
        return _text("canoP studio ne tourne pas sur %s : appelle d'abord open_studio." % HOST, True)
    await asyncio.to_thread(_client_ready.wait)
    if _client["error"] is not None:
        return _text("mcp client unavailable in the studio environment: %s" % _client["error"], True)
    # a tuple once _client_ready is set without error
    httpx2, Client, streamable_http_client = _client["modules"]  # pylint: disable=unpacking-non-sequence

    with open(os.path.join(CONFIG_DIR, "mcp_token"), encoding="utf-8") as fd:
        token = fd.read().strip()
    http = httpx2.AsyncClient(headers={"Authorization": "Bearer " + token},
                              timeout=httpx2.Timeout(30, read=CALL_TIMEOUT))
    async with http:
        transport = streamable_http_client("http://127.0.0.1:%d/mcp" % info["mcp_port"], http_client=http)
        async with Client(transport, cache=None) as client:
            result = await client.call_tool(name, arguments, read_timeout_seconds=CALL_TIMEOUT)
    return {"content": [_content(c) for c in result.content], "isError": bool(result.is_error)}


# --------------------------------------------------------------------------
# stdio: one JSON-RPC message per line
# --------------------------------------------------------------------------

_write_lock = threading.Lock()


def _send(message):
    """Write one JSON-RPC message as a line on stdout."""
    with _write_lock:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _reply(msg_id, result=None, error=None):
    """Send the result, or the error, of the request `msg_id`."""
    message = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        message["error"] = error
    else:
        message["result"] = result
    _send(message)


def _tools():
    """Tool list for tools/list: the local tools, then those of the studio."""
    tools = [(n, d, s) for n, d, s, _ in LOCAL_TOOLS] + [(n, d, s) for n, d, s, _ in studio.TOOLS]
    return [{"name": n, "description": d, "inputSchema": s} for n, d, s in tools]


def _instructions():
    """Server instructions: those of the studio assistant, and how to open the studio."""
    return studio.SYSTEM_PROMPT + (
        "\n\nThe studio is a separate web application. If a tool says it is not running, call open_studio and "
        "give the user the address it returns for their setup: the code-server one, to open in VS Code with "
        "'Simple Browser: Show'; in VS Code Remote-SSH, the canoP icon of the activity bar, or the Ports panel "
        "(VS Code forwards the port to a local port that may differ: keep the path and the key); otherwise the "
        "direct address through an ssh tunnel.")


def _call_tool(msg_id, params):
    """Run a tools/call request, locally or in the studio, and send its result."""
    name = params.get("name")
    args = params.get("arguments") or {}
    try:
        if name in _LOCAL:
            result = _LOCAL[name](args)
        else:
            result = asyncio.run(forward(name, args))
    except Exception as err:  # noqa: BLE001 (reported to the model, the bridge stays up)
        result = _text("%s: %s" % (type(err).__name__, err), True)
    _reply(msg_id, result)


def handle(message):
    """Answer one JSON-RPC message."""
    method, msg_id = message.get("method"), message.get("id")
    params = message.get("params") or {}
    if msg_id is None:  # notifications (initialized, cancelled, ...): nothing to answer
        return
    if method == "initialize":
        _reply(msg_id, {"protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "canop-studio", "version": ""},
                        "instructions": _instructions()})
    elif method == "ping":
        _reply(msg_id, {})
    elif method == "tools/list":
        _reply(msg_id, {"tools": _tools()})
    elif method == "tools/call":
        # calls may take long (wait_for_job): one thread each, so the bridge keeps answering
        threading.Thread(target=_call_tool, args=(msg_id, params), daemon=True).start()
    else:
        _reply(msg_id, error={"code": -32601, "message": "method not found: %s" % method})


def main():
    """Answer the JSON-RPC messages read on stdin, one message or batch per line, until it closes."""
    threading.Thread(target=_import_client, daemon=True).start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        for m in message if isinstance(message, list) else [message]:
            if isinstance(m, dict):
                handle(m)


if __name__ == "__main__":
    main()
