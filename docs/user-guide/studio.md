<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# canoP studio

canoP studio is a web application, built with [trame](https://kitware.github.io/trame/), to prepare,
build, run and look at canoP simulations from a browser. It runs on a login node: the meshes are drawn
by the browser (vtk.js), the server needs neither a GPU nor OpenGL. Its interface is in English or
French: the FR/EN switch of the top bar, saved in its settings (new installations start in English).

- **Run**: load an example of `settings/` or the input file of a run, edit it key by key or as
  text. Each key shows, under the mouse, its role, its type, its default value and, for the options
  of the model, the valid values and the summary of the chosen file; keys that canoP never reads are
  flagged. Launch the run, or compute only its refined initial
  condition (**Initial condition**).
- **Campaign**: parameter studies, see {doc}`campaigns`.
- **View**: fields and colour maps, the AMR mesh, velocity arrows, streamlines, time
  slider, slices or outer surface in 3D, updated while the run writes its outputs. The view and the
  derived fields of each run are Python files of the run (`canoP_view.py`, `canoP_fields.py`),
  reloaded when they are saved.
- **Log**: the logs of the build and of the run, while they are written.
- **Analysis**: the analysis of a campaign (`analysis.py` of the campaign).

The settings panel holds the build settings (sources, build directory, dimension, Kokkos backend and
architectures, environment, CMake options, build on this node or as a Slurm job) and the run settings
(launcher, MPI processes, OpenMP threads, GPUs, Slurm lines). Each Kokkos backend has its own
environment, CMake options and Slurm lines.

## Starting

### In VS Code in the browser (code-server)

From a fresh clone, on a cluster login node or on a Linux or macOS computer:

```bash
tools/install-code-server.sh
```

installs [code-server](https://github.com/coder/code-server) (VS Code in the browser) with the Claude
Code (Open VSX) and canoP studio extensions, prepares the Python environment of the studio (a few
minutes, once) and starts code-server in the background. It needs `curl`, Python 3.10 or later and
access to the internet. Everything goes into `.local/` of the clone, ignored by git: code-server and
its `config.yaml` (with a random password, readable by you only) in `.local/code-server/`, the
environment, settings and secrets of the studio in `.local/canop-studio/`. Deleting `.local/`
uninstalls it. Running the script again is safe: what is there is kept.

| Option | Effect |
|---|---|
| `--user` | Install once for your account, shared by all the clones: code-server in `$WORKDIR/.code-server` (or `~/.local/share/code-server-install`), `~/.config/code-server/config.yaml`. |
| `--port <port>` | Port of code-server (default: the first free one from 8080). |
| `--no-studio-env` | Do not prepare the Python environment of the studio now: run `tools/trame/canop-studio` once in a terminal before using the canoP icon, which needs it. |
| `--no-start` | Do not start code-server. |

The script prints the address of code-server, `http://localhost:<port>/`, and the file that holds its
password. On a remote machine, open first a tunnel from your computer, as printed:

```bash
ssh -L <port>:localhost:<port> <host>
```

In VS Code, the canoP icon of the activity bar starts canoP studio and opens it in the Simple Browser;
the Claude panel asks you to log in once, and Claude Code then drives the studio with its MCP tools
(see below).

code-server keeps running after the terminal or the ssh connection is closed. To start it again, for
example after a reboot of the machine (`--user` for an installation of the account):

```bash
tools/start-code-server.sh
```

It starts code-server in the background unless it already runs, and prints its address again.

### In VS Code with Remote-SSH

Where code-server is not allowed but VS Code Remote-SSH is (for example on some national computing
centres), use VS Code on your computer with its Remote-SSH extension. VS Code forwards the ports of
the node through its own connection: no `ssh -L` tunnel is needed.

1. Connect the window to one fixed login node (`<host>01`, not an alias that picks one of several):
   the studio, its builds and Claude Code run on the node of the window. When ssh keys are not
   allowed, a `ControlMaster` in `~/.ssh/config` of your computer asks the password once.
2. In a terminal of the window, once:

   ```bash
   tools/trame/canop-studio --setup            # Python environment of the studio (pip: needs PyPI)
   tools/trame/canop-studio --install-vscode   # canoP icon in the activity bar
   ```

   then *Developer: Reload Window*. Behind the web proxy of a centre, give it to pip first
   (`export https_proxy=http://<proxy>:<port>`).
3. The canoP icon starts the studio and opens it in the Simple Browser, at the address that VS Code
   forwards. VS Code forwards the port of the studio on the node (8090 or the next free one) to the
   same port of your computer when it is free, else to another one, which changes from one session to
   the next: the *Ports* panel shows it and opens the studio in the browser of your computer. Keep the
   path and the key of the address (`/index.html?secret=...`): without the key the page does not
   connect.

Claude Code: install its VS Code extension in the Remote-SSH window. It runs on the node, reads the
`.mcp.json` of the repository and drives the studio of that node with its MCP tools; `open_studio`
points to the canoP icon or to the *Ports* panel. The node must reach the Claude API over HTTPS. Behind a web
proxy, check that it lets the API through, then give it to Claude Code in `~/.claude/settings.json`
on the node:

```bash
curl -sI -x http://<proxy>:<port> https://api.anthropic.com | head -1
```

```json
{ "env": { "HTTPS_PROXY": "http://<proxy>:<port>" } }
```

### From a terminal

```bash
tools/trame/canop-studio              # first free port from 8090
tools/trame/canop-studio --port 8095  # fixed port
```

The first start creates a Python environment with trame, VTK and MCP (a few minutes, about 900 MB):
in `<canoP>/.local/canop-studio/venv` when `.local/canop-studio` exists, else in
`$WORKDIR/.canop-studio/venv` or `~/.local/share/canop-studio/venv` (`CANOP_STUDIO_VENV` to choose).
The script prints the addresses to open, with a key:

```text
via code-server: http://127.0.0.1:8080/proxy/8090/index.html?secret=...
direct:          http://localhost:8090/index.html?secret=...
```

From code-server on the same node, open the first one. In VS Code with Remote-SSH, open the second
one at the local port that VS Code forwards to it (the *Ports* panel). Otherwise open an ssh tunnel (`ssh -L 8090:localhost:8090 <login
node>`) and the second one. The server keeps running without a browser; Ctrl-C stops it.

### VS Code button

`tools/install-code-server.sh` installs it; in another code-server or VS Code:

```bash
tools/trame/canop-studio --install-vscode
```

installs a small extension (`tools/vscode`) in code-server or VS Code; after *Developer: Reload
Window*, the activity bar has a canoP icon whose panel starts the studio, opens it in the Simple
Browser, stops it or shows its log.

## MCP server for AI agents

The studio serves its actions over MCP, so that Claude Code or another MCP client can drive it:
edit the input file, build, run, follow the logs, run campaigns, change the view, get images and
statistics of the results. Every change appears live in the browser, and the campaign limits set by
the user apply.

| Tools | Purpose |
|---|---|
| `get_status` | settings, build and run states, input file, results, view |
| `list_examples`, `load_ini`, `get_ini_text`, `set_ini_text`, `save_ini` | input files |
| `get_parameters`, `set_parameters` | keys with their types, defaults and valid values |
| `update_settings` | dimension, directories, launcher, processes, threads |
| `build`, `run`, `stop`, `wait_for_job`, `get_log` | build and run |
| `list_campaigns`, `create_campaign`, `add_runs`, `submit_campaign`, `campaign_status`, `wait_campaign`, `stop_campaign` | campaigns |
| `show_run`, `open_results`, `set_view`, `get_view_image`, `field_statistics`, `sample_line` | results |

The file `.mcp.json` at the root of the repository declares the `canop-studio` server for Claude Code:
a bridge (`canop-studio --mcp-bridge`) finds the studio running on the node and forwards the calls; it
adds `open_studio` and `stop_studio`. Other clients register the HTTP endpoint printed at start
(`http://127.0.0.1:8190/mcp`, with the bearer token of `mcp_token`). `AGENTS.md` gives the rules
for agents.

The environment, the CMake options, the Slurm lines and the campaign limits cannot be changed through
MCP.

## Security

The studio runs shell commands under your account (cmake, canoP, the environment lines). It listens on
`localhost` only; the web page needs a random key (`auth_key`) and the MCP server a bearer token
(`mcp_token`), both readable by you only. Do not share the address and do not start it with
`--host 0.0.0.0`.

The settings, keys and logs are in `<canoP>/.local/canop-studio/` for an installation in the clone,
`~/.config/canop-studio/` otherwise.
