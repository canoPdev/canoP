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
- `_campaigns/<campaign>/analysis.py`: the Analyse tab of that campaign.

Change only the run or campaign you were asked about, and keep the functions the studio calls.

## The physics of canoP

The physics is written in C++: the models in `src/models`, their initial and boundary conditions in
`src/init`. Each executable (`canoP_2d`, `canoP_3d`) has every model; the ini chooses the model
(`simulation.model`) and its options (`callback.initial_condition = blast`, ...). `get_parameters`
gives the valid values of the options and the parameters the code reads.

canoP runs on CPUs (OpenMP) or on GPUs (Kokkos backend Cuda, HIP or SYCL with the architecture of the
GPU, setting `kokkos_backend` and `kokkos_arch_gpu`). Each backend and architecture has its own build
directory: build it before running. The GPU environment (modules) and the Slurm partition are set by
the user.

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
- The parameters are found by scanning the C++ sources (`scan_code_parameters` in
  `tools/canop_core.py`): the getters of the ConfigMap with a literal key or a key per axis, and the
  tables of names of the options (`from_name`).

## Git

- Commit or push only when the user asks.
- Do not commit the user's local ini changes or the `external/kalypsso-core` submodule pointer unless
  asked.
