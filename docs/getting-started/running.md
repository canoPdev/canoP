<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Running

## A first run

canoP reads an input file in the ini format. Commented examples for every model are in `settings/`:

```bash
cd _build
mpirun -np 4 ./src/canoP_2d ../settings/settings_onephase_blast.ini
# or: srun --ntasks 4 ./src/canoP_2d --ini ../settings/settings_onephase_blast.ini
```

The model is chosen with `simulation.model` and its options in the `[physics]` section
({doc}`../user-guide/input-file`). The first run of a model compiles its kernels (lines
`pykokkos: <model>/<kernel> compiled` in the log).

`./src/canoP_2d --list` prints the options of each model (initial conditions, boundary conditions,
fluxes, ...) and the directory of the physics.

## What canoP prints

At the start of a run canoP prints every parameter it reads with its value (`; default` when it is
not in the input file), and warns about the keys of the input file that it never reads, usually a
typo. It also prints the directory of the physics (`Physics is ...`), the initial and boundary
conditions, and regularly the step number, the time step and the time. At the end it prints the volume
integrals of the conservative variables at the beginning and at the end of the run
(`diagnostic.conservativity_checks`) and performance counters (cell updates per second).

## Outputs

canoP writes HDF5 files with an XDMF description, in the run directory:

- `<prefix>_iter<step>.h5` and `.xmf`: one output, `io.save_count` of them over the run;
- `<prefix>_main.xmf`: the time series, to open in ParaView or VisIt, or in canoP studio.

The prefix is `io.output_prefix` (`output` by default). The conservative variables are always
written; `io.write_variables` adds derived fields (pressure, temperature, velocity, ...). Each output
also stores the parameters of the run (HDF5 attribute `canop/settings`).

A run restarts from an output with `io.restart_enabled = 1` and `io.restart_filename`.

## Initial condition only

`simulation.nstepmax = 0` runs no time step: canoP refines the initial condition level by level up
to `amr.max_refine` and writes it. The **Condition initiale** button of canoP studio does this
without touching the run ({doc}`../user-guide/studio`).

## Physics directory

canoP reads the physics in `physics/` of its sources, or in the directory given by the environment
variable `CANOP_PHYSICS_DIR` (a relative path is relative to the directory where canoP starts). canoP
studio uses it to give each run the version of the physics of its campaign
({doc}`../user-guide/campaigns`).
