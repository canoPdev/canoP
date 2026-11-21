<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# canoP studio

canoP studio is a web application, built with [trame](https://kitware.github.io/trame/),
to prepare, build, run and look at canoP simulations from a browser:

- **Paramètres**: load one of the ini files shipped with the code
  (`settings/`), edit it section by section or as text, and save it. Each key
  shows its type and its default value found in the C++ sources, and, for the
  options of the model (`callback.initial_condition`, ...), their valid
  values. Keys that the code never reads are flagged, which usually means a
  typo.
- **Journal**: follow the build and run logs while they are written.
- **Visualisation**: show the results of the current run and follow them
  while it runs. The view offers fields and color maps, the AMR mesh,
  streamlines of the velocity, a time slider, and slices or the outer surface
  in 3D.

The studio also serves its tools over MCP, so that Claude Code (or any MCP
client) can drive it: edit the parameters, build, run, read the logs, change
the view, look at images of the results and compute statistics.

The settings panel on the left holds the build settings (sources, build
directory, dimension, modules, cmake options) and the run settings (run
directory, launcher, MPI processes, OpenMP threads, Slurm options).

## canoP on CPUs and GPUs

- **Dimension**: one executable per dimension, `<build>/src/canoP_2d` and
  `canoP_3d`, with every model of the physics (`src/models`); the build makes
  the one of the settings. The model is chosen in the ini, `simulation.model`.
- **Kokkos backend**: OpenMP, or a GPU backend (Cuda, HIP, SYCL) with the
  architecture of the GPU (`Kokkos_ARCH_AMPERE80` for an A100, ...), from the
  Kokkos built by kalypsso-core. Each backend and architecture has its own
  build directory (`<build>_cuda_ampere80`, ...): switching back and forth
  rebuilds nothing. With Cuda the studio gives cmake the `nvcc_wrapper` of
  that Kokkos as the C++ compiler, unless the CMake options name one
  (`-DCMAKE_CXX_COMPILER=...`).
- **GPU environment** (user only): shell lines added to the environment for
  the GPU backends; on Ruche `module load cuda/13.0.2/none-none` by default
  (CUDA 13 with gcc 15: A100, not the V100 of the partitions gpu and
  gpu_test). The
  Slurm lines must give a GPU partition (`#SBATCH --partition=gpua100`); the
  GPUs are requested by `--gpus-per-task` or `--gres=gpu:G` (setting).
- **Parameters**: the keys read by the C++ sources, those computed per axis
  as well (`std::string(AXES[d]) + "_c"`: `blast.x_c`, ...); the valid values
  of the options come from the tables of names of the code (`from_name`).
- **Outputs**: `<io.output_prefix>_main.xmf` and `_iter*.xmf` (prefix
  `output` by default); the runs of the older canoP named by
  `output.outputPrefix` are still found.

The meshes are drawn by the browser with vtk.js, so the server needs no GPU
and no OpenGL. It runs on a login node.

## Starting it

```bash
tools/trame/canop-studio              # first free port from 8090
tools/trame/canop-studio --port 8095  # fixed port, fails if it is taken
```

The first start creates a Python virtual environment with trame, VTK and
MCP. This takes a few minutes, about 900 MB and 9000 files.
It goes to `<canoP>/.local/canop-studio/venv` when that folder exists (see
below), else to `$WORKDIR/.canop-studio/venv` when `WORKDIR` is set, because home
directories often have a small file quota, and to
`~/.local/share/canop-studio/venv` otherwise. Set `CANOP_STUDIO_VENV` to put
it elsewhere, and run `tools/trame/canop-studio --setup` to reinstall it.

The script prints the addresses to open, with a key:

```
via code-server : http://127.0.0.1:8080/proxy/8090/index.html?secret=...
en direct       : http://localhost:8090/index.html?secret=...
```

- With code-server, open the first address, on the same host and port as
  code-server itself. code-server forwards `/proxy/<port>/` to the
  application, and asks for its own login first. This only works when the
  application runs on the node of code-server (ruche01 vs ruche02): start it
  from a code-server terminal. The address is only printed in that case.
- Otherwise, open an ssh tunnel from your machine, then open the second
  address:

  ```bash
  ssh -L 8090:localhost:8090 <login node>
  ```

The server keeps running when no browser is connected. Stop it with Ctrl-C.

Port 8080 is often taken, by code-server for example. Opening
`localhost:8080` then reaches that other service, which may answer
`401 Unauthorized`.

## From a fresh clone

```bash
tools/install-code-server.sh          # then, later: tools/start-code-server.sh
```

installs a VS Code in the browser (code-server) with the Claude Code and
canoP studio extensions, prepares the Python environment of the studio and
starts code-server, on a cluster login node or on a Linux or macOS
computer. Everything goes in the clone, in `.local/` (ignored by git;
deleting it uninstalls everything):

- `.local/code-server/`: code-server, its data and extensions, and
  `config.yaml` (readable by you only): it listens on `127.0.0.1` only, with
  a random password;
- `.local/canop-studio/`: the Python environment, settings, secrets and logs
  of the studio, which uses this folder instead of `~/.config/canop-studio`
  as soon as it exists.

`tools/start-code-server.sh` starts code-server in the background (it keeps
running after you log out) and prints its address, and the `ssh -L` tunnel
to open from your computer when you are connected by ssh. Options of the
installer: `--user` (one installation for your account, shared by all
clones: `$WORKDIR/.code-server` or `~/.local/share/code-server-install`,
`~/.config/code-server/config.yaml`), `--port`, `--no-studio-env`,
`--no-start`. Running it again is safe.

On a cluster, the clone may be on a file system with a small file quota:
the local installation takes about 17 000 files (`--user` then puts them in
`$WORKDIR`).

## Button in VS Code

```bash
tools/trame/canop-studio --install-vscode
```

builds a small extension (`tools/vscode`, no dependency) and installs it in
code-server, or in VS Code when `code` is found; then reload the window
(*Ctrl+Shift+P > Developer: Reload Window*). The activity bar on the left gets
a canoP studio icon. Its panel shows whether the studio runs on the node, and
starts it if needed, opens it in the Simple Browser, stops it, or shows its log.
It calls `canop-studio --open | --stop | --status`, which print one JSON object
and can be used from a terminal as well.

## MCP

The studio serves these tools over MCP:

| Tool | What it does |
|---|---|
| `get_status` | settings, build and run states, ini file, loaded results, view |
| `list_examples`, `load_ini`, `get_ini_text`, `set_ini_text`, `save_ini` | ini files |
| `get_parameters`, `set_parameters` | keys with their code defaults, types and valid values; set or remove keys |
| `update_settings` | dimension, directories, launcher, MPI processes, OpenMP threads |
| `build`, `run`, `stop`, `wait_for_job`, `get_log` | build and run |
| `open_results`, `set_view` | load the outputs, change field, time, color map, mesh, streamlines, 3D slice |
| `get_view_image` | PNG of the field or 3D slice, drawn by matplotlib on the server |
| `field_statistics`, `sample_line` | min, max, means, integral, cells per AMR level; profile along a segment |

Every change appears live in the browser. The shell fields (modules, cmake
options, extra arguments, Slurm lines) cannot be changed by the tools.

**From Claude Code in VS Code.** The `.mcp.json` file at the root of the
repository declares the `canop-studio` MCP server, so Claude Code opened on
the canoP repository (VS Code extension or `claude` in a terminal) has the
tools without any setup; it asks once to approve the server. That server is
a small bridge (`canop-studio --mcp-bridge`, `canop_mcp_bridge.py`): it finds
the studio running on the node from `~/.config/canop-studio/studio-<host>.json`,
written by the studio at start, and forwards the calls. It adds two tools:

- `open_studio` starts the studio on the node if needed, in the background
  (log in `$WORKDIR/.canop-studio/studio-<host>.log`), and returns its
  addresses. Open the code-server one in VS Code with
  *Ctrl+Shift+P > Simple Browser: Show*, beside the Claude Code panel.
- `stop_studio` stops it; builds and runs already started keep going.

Claude Code then works with your Claude subscription; no API key is needed.
The virtual environment must exist: start `canop-studio` once by hand first.

**From another MCP client.** At start, the studio serves MCP on
`http://127.0.0.1:8190/mcp` (first free port from 8190, or `--mcp-port`) and
prints the command to register it, once:

```bash
claude mcp add --transport http canop-studio http://127.0.0.1:8190/mcp \
  --header "Authorization: Bearer $(cat ~/.config/canop-studio/mcp_token)"
```

Claude Code must run on the same node as the studio. The token is created
once and kept in `~/.config/canop-studio/mcp_token`, readable by you only, so
the registration survives restarts as long as the port stays the same.
`--no-mcp` disables the MCP server.

## Security

The application runs shell commands under your account: cmake, the solver,
and the lines of the environment field. It is protected as follows:

- It listens on `localhost` only.
- The websocket requires a random key, printed in the address above. It is
  kept in `~/.config/canop-studio/auth_key`, which only you can read, so the
  address stays the same from one start to the next (the studio also takes
  the port of its previous start when it is free). Delete the file to get a
  new key.
- The MCP server listens on `127.0.0.1` only and requires the bearer token of
  `~/.config/canop-studio/mcp_token`.

Do not share the address, and do not start it with `--host 0.0.0.0`.

## Files

| File | Content |
|---|---|
| `canop_app.py` | the application |
| `canop_assistant.py` | tools and MCP server |
| `canop_mcp_bridge.py` | stdio MCP bridge started by Claude Code (`../../.mcp.json`) |
| `canop_launch.py` | start, stop and find the studio of the node (bridge, `--open`, `--stop`, `--status`) |
| `../vscode/` | VS Code extension: activity bar button (`--install-vscode`) |
| `canop-studio` | start script, creates the virtual environment |
| `requirements.txt` | Python dependencies |
| `../canop_core.py` | ini editing, code scan, build and run, shared with the ParaView plugin |

The settings and the last ini file are saved in `settings.json`, and the
secrets, ports and logs beside it, in `<canoP>/.local/canop-studio/` for an
installation in the clone, `~/.config/canop-studio/` otherwise (the paths
`~/.config/canop-studio/...` above then read `.local/canop-studio/...`).

Builds and runs work as in the ParaView plugin (`tools/paraview`): the build
log is `<build>/canoP_build.log`, and each run writes its ini file and
`canoP.log` in the run directory. The run directory defaults to
`<build>/runs/<ini name>`. Runs started with `sbatch` are followed with
`squeue` and `sacct`.
