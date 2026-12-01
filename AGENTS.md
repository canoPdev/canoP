# Instructions for AI agents

These rules apply to any coding agent or LLM working in this repository (Claude Code, Codex, Cursor,
Gemini CLI, ...). Read them before running anything.

## canoP studio: use it through its MCP tools only

canoP studio (`tools/trame/`) is a web application around canoP. It holds the shown run, the
campaigns, the build and the jobs. It exposes MCP tools for agents through the `canop-studio` server
(declared in `.mcp.json`; the server instructions come with the connection). **When you use the
studio (edit an ini, build, run, run a campaign, look at results), go through these tools only.** The
user sees every change live in the browser, and the studio applies the campaign limits (runs, cores,
GPUs, core-hours) that the user set.

| To do                        | Use                                                                    |
|------------------------------|------------------------------------------------------------------------|
| state of the studio          | `get_status`                                                           |
| read or edit the ini         | `get_parameters`, `set_parameters`, `get_ini_text`, `set_ini_text`, `save_ini`, `load_ini`, `list_examples` |
| build, run, stop, logs       | `build`, `run`, `stop`, `wait_for_job`, `get_log`                      |
| studio settings              | `update_settings` (only the fields it accepts)                         |
| parameter studies            | `list_campaigns`, `create_campaign`, `add_runs`, `submit_campaign`, `campaign_status`, `wait_campaign`, `stop_campaign` |
| results                      | `show_run`, `open_results`, `set_view`, `get_view_image`, `field_statistics`, `sample_line` |
| studio not running           | `open_studio`                                                          |

Never, when using the studio:

- edit, create or delete files in `.local/canop-studio/` (settings, tokens, logs, studio state);
- edit, create or delete signac data in `_campaigns/`: `signac.rc`, `signac_statepoint.json`,
  `signac_job_document.json`, `signac_project_document.json`, or run directories (`workspace/<id>/`);
- commit, reset, check out or rewrite the git repository of a campaign (`_campaigns/<campaign>/.git`):
  the studio commits there at each launch, and records the commits in the runs;
- submit or cancel jobs yourself: `sbatch`, `srun`, `scancel`, `python project.py submit` or
  `python project.py run`. Submitting outside the studio bypasses its campaign limits;
- stop, kill or restart the studio process (`kill`, `pkill`, `canop-studio` with other options);
- change user-only settings in another way: the shell environment, modules, CMake options, Slurm
  lines and the campaign limits are left to the user on purpose;
- set `confirmed_by_user` without an explicit go-ahead from the user in this conversation.

If a tool is missing, refuses an action or returns an error, **tell the user and stop**. Do not work
around it by touching files or Slurm directly. If the `canop-studio` tools do not show up in your
client, ask the user to reconnect the MCP server.

Before `submit_campaign`, tell the user how many runs with which parameters and the resources
(nodes, cores, GPUs, time). More than a few tens of runs needs their explicit go-ahead.

### Files that are meant to be edited

Some files of a campaign are user analysis code. The studio reloads them as soon as they are saved.
You may edit them when the user asks for a change of the view or of the analysis:

- `_campaigns/<campaign>/workspace/<id>/canoP_view.py` and `canoP_fields.py`: the view and derived
  fields of that run;
- `_campaigns/<campaign>/analysis.py`: the Analyse tab of that campaign;
- `_campaigns/<campaign>/physics/`: the physics of that campaign (see below), when the user asks for
  a change of the physics of its runs.

Change only the run or campaign you were asked about, and keep the functions the studio calls.

## The physics of canoP

The physics is written in Python with pykokkos, one directory per model in `physics/` (see
`Readme.md`, "Physics of a model"). The ini chooses the model (`simulation.model`) and its options:
`physics.initial_condition = blast` is the file `physics/<model>/initial_conditions/blast.py`.

Each campaign of the studio (`hors-campagne` included) has its own copy of the physics,
`_campaigns/<campaign>/physics/`, made from `physics/` of the sources when the campaign is made, in
the git repository of the campaign. The runs of the studio use that copy, not `physics/` of the
sources: to change the physics of a run, edit the `physics/` of its campaign. At each launch the
studio commits it if it changed, copies that commit in the run directory (`canoP_physics/`, read by
canoP through `CANOP_PHYSICS_DIR`) and writes the commits of canoP and of the physics at the top of
the ini (`# [canoP studio]` lines). `physics/` of the sources is used by the tests, by runs outside
the studio, and as the starting point of new campaigns.
`get_parameters` gives the valid values of the options and the parameters of the physics. A change of
a file of the physics recompiles the kernels of that model at its next run (about 10 s per kernel,
`physics/jit.py`; about 1 min more the first time for a compiler and Kokkos).

canoP runs on the host (Kokkos backend OpenMP) or on a GPU (Cuda for NVIDIA, HIP for AMD, with the
architecture of the GPU, e.g. `kokkos_arch_gpu = AMPERE80` for an A100, `AMD_GFX90A` for an MI250X).
canoP builds its shared Kokkos (at the first
configuration of a build directory, a few minutes), pykokkos-base and pykokkos (submodule
`external/pykokkos`). Each backend has its own environment, CMake options and Slurm lines of the
runs (user only, switched with `kokkos_backend`, as is the GPU architecture); the environment gives a python3, from which canoP
makes its venv `.local/python<version>` (numpy, h5py, pybind11 3.1.0) when it lacks them.
`build_launcher = sbatch` compiles on a compute node (a Slurm job of `build_jobs` cores; Cuda and HIP
need no GPU to compile). On a GPU the kernels of the physics are compiled by the first run on a GPU node
(20 to 45 s each), not on a login node.

## Developing canoP studio itself

Changing the code of the studio (`tools/canop_core.py`, `tools/trame/`) is development, not use. Do it
only when the user asks for a change of the studio.

- Test offline with an isolated configuration: `CANOP_STUDIO_CONFIG=<scratch dir>`. Without it, tests
  that import `canop_app` overwrite the user's real `.local/canop-studio/settings.json`. Check that
  file is unchanged afterwards.
- `canop_fields.py`, `canop_view.py`, `canop_campaign.py`, `canop_journal.py` and `canop_analysis.py`
  are reloaded by the running studio when saved. Other changes need a studio restart: ask the user
  first, because it interrupts their page.
- Changes of `tools/trame/campaign_template/` apply to new campaigns. Existing campaigns keep their
  own copies.
- The parameters of the physics are found by `tools/canop_physics.py`, run in a subprocess: it runs
  the `params(dim)` functions of the models and options with stand-ins for pykokkos and `canop_cpp`.

## Git

The rules of the repository are in `CONTRIBUTING.md`; for agents:

- Commit or push only when the user asks.
- Never push to `main` (protected): work on a branch from `main` (`feature/...`, `fix/...`,
  `docs/...`), push that branch to GitHub (`origin`) and let the user open and merge the pull request.
- Never create, move or delete a release tag (`v*`) unless the user asks for that release.
- Add a line to the `Unreleased` section of `CHANGELOG.md` for a user-visible change.
- Do not commit the user's local ini changes or the `external/kalypsso-core` submodule pointer unless
  asked.
