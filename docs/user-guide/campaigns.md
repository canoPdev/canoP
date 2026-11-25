<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Campaigns

A campaign of canoP studio is a parameter study: a base input file and the values of the parameters
that vary. It is a [signac](https://signac.io) project in `_campaigns/<campaign>/`, one run directory
per combination of values (`workspace/<id>/`, with its input file, log, outputs, view and metrics).
The runs of the **Run** tab belong to the campaign `hors-campagne`.

## Making and launching a campaign

In the **Campagne** tab, give a name, a base input file and one line per varied parameter:

```text
simulation.cfl = 0.4, 0.6, 0.8
amr.max_refine = 7, 8
launch.nprocs = 4, 8
```

The campaign holds one run per combination (here 18). `launch.*` keys vary the execution of the run
(`nprocs`, `omp_threads`, `nodes`, `time`, `partition`, `gpus_per_task`) instead of its input file.
Runs can be added later. **Lancer les runs préparés** submits the prepared runs as Slurm jobs
(signac-flow, `project.py` of the campaign). Before submitting, the studio checks the limits set in
its settings: runs per submission, runs per campaign, nodes, cores and GPUs per run, core-hours and
GPU-hours per submission.

The table of the campaign shows the state of each run (préparé, en file, en cours, terminé,
interrompu, échoué), its parameters and its metrics; a run can be shown in the Visualisation or loaded
in the editor of the Run tab. `analysis.py` of the campaign defines the plots of the **Analyse** tab.

## Physics and versioning

Each campaign is a git repository with its own copy of the physics, `_campaigns/<campaign>/physics/`,
copied from `physics/` of the sources when the campaign is made. The runs of the campaign use this
copy: edit it to change their physics. At each launch the studio:

1. commits the physics of the campaign if it changed;
2. copies the physics of that commit into the run directory (`canoP_physics/`, given to canoP by
   `CANOP_PHYSICS_DIR`): a later edit does not change a run already queued;
3. writes at the top of the input file of the run the commits of canoP (with its submodules and
   modified files) and of the physics, as `# [canoP studio]` comment lines;
4. commits the input files, the views, `analysis.py` and the signac files of the campaign.

The repository keeps only these files (its `.gitignore` lists them): outputs, logs and the copies of
the physics in the runs are not versioned. Each run records the commits of its launch, shown in the
studio.

## Reproducing a campaign

The `README.md` of each campaign explains it: build canoP at the commit written in the input files,
clone the repository of the campaign into `_campaigns/<campaign>` of that canoP (switch to a branch
to start from an older commit), then **Préparer à nouveau** puts back the runs submitted in the
original campaign in the prepared state, and **Lancer les runs préparés** runs them again.

## Initial condition only

The **Condition initiale** button of the Run tab runs the input file of the editor without any time
step (`simulation.nstepmax = 0`) and shows the refined initial condition in the Visualisation. The run
is not launched and nothing is committed: the output goes to `<run>/condition_initiale/` (ignored by
the repository of the campaign), with the current physics of the campaign. **Revenir au run** shows the
outputs of the run again.
