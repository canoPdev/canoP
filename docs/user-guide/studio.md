<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# canoP studio

canoP studio is a web application, built with [trame](https://kitware.github.io/trame/), to prepare,
build, run and look at canoP simulations from a browser. It runs on a login node: the meshes are drawn
by the browser (vtk.js), the server needs neither a GPU nor OpenGL. Its interface is in French.

- **Run**: load an example of `settings/` or the input file of a run, edit it key by key or as
  text. Each key shows, under the mouse, its role, its type, its default value and, for the options
  of the model, the valid values and the summary of the chosen file; keys that canoP never reads are
  flagged. Launch the run, or compute only its refined initial
  condition (**Condition initiale**).
- **Campagne**: parameter studies, see {doc}`campaigns`.
- **Visualisation**: fields and colour maps, the AMR mesh, velocity arrows, streamlines, time
  slider, slices or outer surface in 3D, updated while the run writes its outputs. The view and the
  derived fields of each run are Python files of the run (`canoP_view.py`, `canoP_fields.py`),
  reloaded when they are saved.
- **Journal**: the logs of the build and of the run, while they are written.
- **Analyse**: the analysis of a campaign (`analysis.py` of the campaign).

The settings panel holds the build settings (sources, build directory, dimension, Kokkos backend and
architectures, environment, CMake options, build on this node or as a Slurm job) and the run settings
(launcher, MPI processes, OpenMP threads, GPUs, Slurm lines). Each Kokkos backend has its own
environment, CMake options and Slurm lines.

## Starting

```bash
tools/trame/canop-studio              # first free port from 8090
tools/trame/canop-studio --port 8095  # fixed port
```

The first start creates a Python environment with trame, VTK and MCP (a few minutes, about 900 MB):
in `<canoP>/.local/canop-studio/venv` when `.local/canop-studio` exists, else in
`$WORKDIR/.canop-studio/venv` or `~/.local/share/canop-studio/venv` (`CANOP_STUDIO_VENV` to choose).
The script prints the addresses to open, with a key:

```text
via code-server : http://127.0.0.1:8080/proxy/8090/index.html?secret=...
direct          : http://localhost:8090/index.html?secret=...
```

From code-server on the same node, open the first one. Otherwise open an ssh tunnel
(`ssh -L 8090:localhost:8090 <login node>`) and the second one. The server keeps running without a
browser; Ctrl-C stops it.

### From a fresh clone

```bash
tools/install-code-server.sh          # later: tools/start-code-server.sh
```

installs code-server (VS Code in the browser) with the Claude Code and canoP studio extensions,
prepares the Python environment of the studio and starts code-server, on a cluster login node or on a
Linux or macOS computer. Everything goes into `.local/` of the clone (ignored by git); `--user` installs
once for the account instead.

### VS Code button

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
