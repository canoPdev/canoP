<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# canoP studio

canoP studio is a web application, built with [trame](https://kitware.github.io/trame/),
to prepare, build, run and look at canoP simulations from a browser (user documentation:
`docs/user-guide/studio.md` and `campaigns.md`, <https://canop.readthedocs.io>):

- **Run**: load one of the ini files shipped with the code
  (`settings/`), edit it section by section or as text, and save it. Each key
  shows its type and its default value found in the C++ sources and in the
  physics written in Python (`physics/`), and, for the options of the model
  (`physics.initial_condition`, ...), their valid values. Keys that the code
  never reads are flagged, which usually means a typo.
- **Log**: follow the build and run logs while they are written.
- **View**: show the results of the current run and follow them
  while it runs. The view offers fields and color maps, the AMR mesh,
  streamlines of the velocity, a time slider, and slices or the outer surface
  in 3D.

The studio also serves its tools over MCP, so that Claude Code (or any MCP
client) can drive it: edit the parameters, build, run, read the logs, change
the view, look at images of the results and compute statistics.

The settings panel on the left holds the build settings (sources, build
directory, dimension, Kokkos backend and architectures, modules, cmake
options, where to compile) and the run settings (run directory, launcher, MPI
processes, OpenMP threads, Slurm options). The environment, the CMake options
and the Slurm lines of the runs are those of the Kokkos backend chosen.

## canoP with its physics in Python

canoP embeds the Python of the environment, and builds its shared Kokkos,
pykokkos-base and pykokkos itself (see the Compilation section of the main
`Readme.md`):

- **Environment, CMake options, Slurm lines of the runs** (settings panel,
  user only): each Kokkos backend has its own, switched with the backend
  (the Cuda environment adds the CUDA toolkit, the Cuda Slurm lines give a
  GPU partition). The environment gives the compilers, CMake, MPI, HDF5
  and a `python3` (>= 3.11, e.g. that of a module): the build gives it to
  cmake, unless the CMake options name a `-DPython3_EXECUTABLE`. When it
  lacks numpy or pybind11 3.1.0, the first configuration makes the venv
  `<canoP>/.local/python<version>` from it (numpy, h5py, pybind11 3.1.0; pip needs
  access to PyPI once), shared by all the build directories; a Python that
  has them (a venv or a conda environment first in the `PATH`) is used as is. The runs
  need the compiler and cmake as well: pykokkos compiles the kernels of the
  physics at their first use.
- **Pre-filled values**: the Slurm lines give a partition of the cluster
  found with `sinfo` (the default one for the CPU runs and the builds, one
  with GPUs for the GPU runs, preferably the one whose name tells the GPU of
  the architecture: `a100` for `AMPERE80`), one hour or less; the partitions
  and their limits are listed under the Slurm options of the runs. The
  modules and the GPU architecture cannot be found: where a module system is
  found, those of the Ruche cluster (Paris-Saclay), elsewhere comments. The
  studio depends on none of these values: edit them for another machine. The
  environment is kept to the minimum: the modules (a Python one included)
  and `export CC=gcc CXX=g++` (the gcc module has no `cc`); the CUDA module
  for Cuda.
- **CMake options**: one per line or several per line (a line may end with
  `\`). The studio adds the backend and the architectures of Kokkos, and
  removes `-DKALYPSSO_CORE_KOKKOS_BACKEND`, `-DKokkos_ARCH_*` and
  `-DKALYPSSO_CORE_KOKKOS_BUILD` from the field.
- **Kokkos**: the first configuration of a build directory builds and
  installs the shared Kokkos of canoP in `<build>/_deps/kokkos` (a few
  minutes), with the backend (OpenMP or Cuda) and the architectures of the
  settings (`Kokkos_ARCH`); each combination has its own build directory
  (`<build>_cuda_ampere80`). pykokkos-base is compiled with canoP.
- **Build on a compute node**: "Compiler sur" (`build_launcher`) chooses
  this node (`direct`) or a Slurm job (`sbatch`): one task with "Jobs de
  compilation" cores, the Slurm lines of the build (user only, partition
  and time). The log is `<build>/canoP_build.log` as for a direct build.
  A Cuda build needs no GPU: it can be done on a CPU node.
- **GPU (Cuda)**: choose the architecture of the GPU (`AMPERE80` for an
  A100: the build node has no GPU to detect it). The build gives cmake the
  `nvcc_wrapper` of the sources of Kokkos as the C++ compiler, and canoP
  applies its kalypsso-core patch (`cmake/patches/`). The kernels of the
  physics are compiled by the first run on a GPU node (nvcc, 20 to 45 s
  each, more on a loaded file system): importing pykokkos initializes
  Kokkos, which needs a GPU. The GPUs are requested by `--gpus-per-task` or
  `--gres=gpu:G` (setting).
- **Dimension**: one executable per dimension, `<build>/src/canoP_2d` and
  `canoP_3d`; the build makes the one of the settings. The model of the
  physics (`physics/<model>/`) is chosen in the ini, `simulation.model`.
- **First run of a model**: pykokkos compiles its kernels (about 10 s each,
  a `pykokkos: ... compiled` line in the log; about 1 min more the first
  time for a compiler and Kokkos), kept in `<build>/pykokkos_cache`; again
  after a change of a file of its physics.
- **Physics of a campaign**: each campaign (`hors-campagne` included) is a
  git repository with its own physics, `_campaigns/<campaign>/physics/`,
  copied from `physics/` of the sources when the campaign is made: the
  physics of its runs is edited there. At each launch the studio commits it
  if it changed, copies that commit in the run directory (`canoP_physics/`,
  given to canoP by `CANOP_PHYSICS_DIR`: a later edit does not change a run
  already launched), writes the commits of canoP and of the physics at the
  top of the ini of the run (`# [canoP studio]` lines, also in the document
  of the run) and commits the inis, views, `analysis.py` and signac files.
  The studio refuses to launch with an executable that does not read
  `CANOP_PHYSICS_DIR`. The `README.md` of each campaign tells how to
  reproduce it from a clone of its repository (button "Prepare again"
  of the Campaign tab).
- **Initial condition alone**: the button "Initial condition" of the Run
  tab runs the ini of the editor without any time step
  (`simulation.nstepmax = 0`: canoP writes one output, the initial
  condition refined level by level up to `amr.max_refine`) and shows it in
  the View tab. The run is not launched and nothing is committed: the
  outputs go to `<run>/condition_initiale/` (or
  `_campaigns/<campaign>/condition_initiale/` when the editor has no run),
  ignored by the repository of the campaign, with the current physics of
  the campaign (`CANOP_PHYSICS_DIR`), the launcher and execution settings of
  the run. Its view files are links to those of the run. "Revenir au run"
  shows the outputs of the run again.
- **Parameters**: the keys of the physics are often computed
  (`get_real(name, a + "_c", 0.5) for a in AXES`), so the studio runs the
  `params(dim)` functions of each model and option in a subprocess
  (`tools/canop_physics.py`), with stand-ins for pykokkos and for the module
  that canoP embeds: nothing is compiled. The physics scanned is that of the
  campaign of the run in the editor.
- **Outputs**: `<io.output_prefix>_main.xmf` and `_iter*.xmf` (prefix
  `output` by default).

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
via code-server: http://127.0.0.1:8080/proxy/8090/index.html?secret=...
direct:          http://localhost:8090/index.html?secret=...
```

- With code-server, open the first address, on the same host and port as
  code-server itself. code-server forwards `/proxy/<port>/` to the
  application, and asks for its own login first. This only works when the
  application runs on the node of code-server (one login node of several): start it
  from a code-server terminal. The address is only printed in that case.
- In VS Code with Remote-SSH (where code-server is not allowed), use the
  canoP icon (below), or the second address at the local port that VS Code
  forwards to it (Ports panel; it may differ from the port of the node).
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
