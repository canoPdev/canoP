<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# 2. A run outside campaigns

This page runs the blast example of the single-phase model: a disc of high pressure in a gas at
rest, on an adaptive mesh. The run belongs to the campaign `hors-campagne`, which holds the runs
made outside parameter studies.

## The input file

In the **Run** tab, choose `settings/settings_onephase_blast.ini` in **Examples provided with the
code**. The editor shows the input file twice: by section on the left, as text on the right; a change
on one side is written to the other when the field is left.

```{image} images/run-example.webp
:alt: The blast example in the editor of the Run tab
:width: 100%
```

Each key shows its value and its type; **×** removes it from the file. **Filter the parameters**
keeps the keys whose name contains a text, and **Show the defaults of the code** adds the keys that
the file does not set, with the default value of the code. Under the mouse, a key gives its
description, its type, its default value and the files of the code or of the physics that read it:

```{image} images/run-key-help.webp
:alt: The description of the key blast.radius under the mouse
:width: 544px
```

A key that canoP never reads is flagged, which usually means a typo. **Rescan the code** reads the
keys again after a change of the physics.

## Into a campaign

The status line reads *No run*: an example is a base, not a run. **Load into the campaign** (here
`hors-campagne`) makes a run of it, a directory `_campaigns/hors-campagne/workspace/<id>/` with its
own copy of the input file. From then on, the editor edits that copy, and **Run** relaunches the
same run in place. The fields under the status line override, for this run only, the number of
processes and threads and, with Slurm, the nodes, the time and the partition (empty: the value of
the Execution panel, shown in grey).

## The initial condition

**Initial condition** runs canoP without any time step (`simulation.nstepmax = 0`): it builds the
initial condition, refined level by level up to `amr.max_refine`, and writes it. It is shown in the
**View** tab as soon as it is written; the box **Mesh** shows the blocks of the adaptive mesh, finer
around the disc:

```{image} images/run-initial-condition.webp
:alt: The initial condition of the blast example, with its adaptive mesh
:width: 100%
```

This is the quickest way to check a new initial condition or new refinement settings before a run.
The first time a model runs, pykokkos compiles its kernels (about 10 s each, a line
`pykokkos: ... compiled` in the log for each); they are kept in `<build>/pykokkos_cache` for the next
runs.

## The run

**Run** launches canoP with the launcher of the Execution panel; the chip next to the buttons shows
`run: running`, then `run: finished`. The **Log** tab, **Simulation**, follows the log of canoP while it is written:
the time steps, the outputs, and at the end the conservation of the integrals, the histogram of the
levels of the mesh and the timings:

```{image} images/run-log.webp
:alt: The end of the log of the run
:width: 100%
```

The **View** tab follows the outputs while the run writes them (**Follow the run**). **Field** and
**Colormap** choose what is drawn, **Auto range** fits the colours to the values of each output (or
type the bounds in the legend), **Velocity** draws arrows of the velocity, and the slider at the
bottom goes through the outputs (▶ plays them). In 3D, the view shows a slice along an axis or the
outer surface.

```{image} images/run-view.webp
:alt: The density at the end of the run, with the mesh
:width: 100%
```

The view and the derived fields of a run are Python files of its directory, `canoP_view.py` and
`canoP_fields.py`, reloaded when they are saved: see {doc}`../user-guide/studio`.

## The run in its campaign

The **Campaign** tab lists the runs of `hors-campagne`. A click on a run gives its directory, its
outputs, the versions of canoP and of the physics it ran with (the physics of the campaign is a git
repository, copied into `canoP_physics/` of the run at each launch), its parameters and its metrics.
**View** shows it in the Run, Log and View tabs; **Delete** removes it.

```{image} images/run-campaign.webp
:alt: The run in the table of the campaign hors-campagne, with its details
:width: 100%
```

Next: {doc}`campaign`.
