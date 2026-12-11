<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Architecture

```text
src/
├── canoP.cpp            main program, compiled once per dimension (canoP_2d, canoP_3d)
├── Simulation.h         the solver: mesh, ghost cells, time integration, AMR, outputs
├── Simulation_impl.h
├── scheme/              finite volume kernels: slopes, update, Runge-Kutta, scheme options, limiters, GRU
├── python/              embedded interpreter and the model seen by the solver
└── settings/            parameters of a run and their translation for kalypsso-core
physics/                 the models, in Python with pykokkos (see the physics guide)
tools/                   canoP studio (tools/trame), the VS Code extension, scanners of the parameters
test/                    unit, regression and physics tests
```

## Solver

`canoP.cpp` reads the input file (`settings/Settings.h`), translates its sections into the parameters
of kalypsso-core (`settings/KalypssoSettings.h`), starts the Python interpreter and runs
`Simulation<dim, device>`. The simulation does not depend on the model: its variables are known at
run time, from the physics.

The mesh is a p4est forest managed by kalypsso-core: each octant is a block of `bx`<sup>dim</sup>
cells. A time step:

1. fills the ghost cells of the blocks from their neighbours (AMR levels and MPI processes) and from
   the boundary condition;
2. converts the conservative variables to primitive variables and computes their limited slopes
   (`scheme/Slopes.h`);
3. computes the fluxes of the faces with the model (`python/Physics.h`) and updates the cells
   (`scheme/Update.h`), with the left and right fluxes of non-conservative models;
4. for `time_order = 2`, does a second stage and averages (`scheme/RungeKutta.h`);
5. applies the relaxations of the model.

With `simulation.gru_enabled = 1`, steps 2 to 4 are the GRU scheme (`scheme/GRU.h`): the interface
states of the faces (model), the upwind transport with a random draw at the material interface, the
end of the update (model); after an AMR cycle, refined cells copy their parent and coarsened cells
crossed by the interface take the state of one child (`gru::RemapFunctor`).

The mesh is adapted with the refinement criterion of the model every `amr.cycle_frequency` steps (every
step by default), and the load is balanced between the MPI processes every
`amr.load_balancing_frequency` steps.

## Physics

`python/PythonInterpreter.h` starts the interpreter embedded in canoP and imports the physics package
(`physics/` of the sources or `CANOP_PHYSICS_DIR`). `python/Physics.h` holds the model for the solver:
its variables, and the calls to its kernels with the Kokkos views of the solver as numpy arrays, without
copy. pykokkos runs the kernels with the Kokkos runtime of canoP.

## Settings

`settings/Settings.h` reads the input file, records every parameter read with its value (printed at
the start and written in the outputs) and reports the keys that are never read.
`settings/KalypssoSettings.h` turns the sections `simulation`, `amr`, `io` and `physics` into the parameters
of kalypsso-core: cell levels into octant levels, the brick of trees, the outputs.

## Tools

- `tools/trame/`: canoP studio ({doc}`../user-guide/studio`);
- `tools/canop_core.py`: input files, scan of the parameters of the C++ sources, build and run, shared
  by the studio;
- `tools/canop_physics.py`: scan of the parameters of the physics (it runs the `params` functions with
  a stand-in for pykokkos); also used to generate the {doc}`../physics-guide/reference`;
- `tools/vscode/`: the VS Code extension of the studio.
