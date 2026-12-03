<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# The physics package

The physics of canoP is the Python package `physics/`, written with
[pykokkos](https://github.com/kokkos/pykokkos). Adding an initial condition, a boundary condition, a
flux or a whole model does not require compiling canoP again.

```text
physics/
├── __init__.py          make_physics(): entry point called by canoP
├── common.py            options and parameters of a run, assembly and launch of the kernels
├── loops.py             loops over the cells, faces and octants (the kernels), shared by the models
├── jit.py               compilation of the kernels with a precompiled header
└── <model>/             one directory per model (simulation.model)
    ├── __init__.py      variables(dim) and params(dim) of the model
    ├── model.py         states, equation of state, conversions, reconstruction, walls
    ├── gru.py           what the model gives to the GRU scheme (optional)
    ├── initial_conditions/     one file per value of physics.initial_condition
    ├── boundary_conditions/    ... of physics.boundary_condition
    ├── refine_conditions/      ... of physics.refine_condition
    ├── hyperbolic_fluxes/      ... of physics.hyperbolic_flux
    ├── diffusion_fluxes/       ... of physics.diffusion_flux
    ├── sources/                ... of physics.source
    └── relaxations/            ... of physics.relaxation
```

## How canoP uses it

canoP embeds the Python interpreter, imports `physics` and calls `make_physics(model, dim, ...)` once
per run. The returned object gives the variables of the model and launches its kernels on the arrays
of canoP, without copy: the arrays are numpy arrays (and Kokkos views for the kernels) on the memory
of canoP, host or GPU, indexed `[octant][variable][cell]` with `cell = i + n (j + n k)` in a block of
`n`<sup>dim</sup> cells (with its ghost cells where needed).

The kernels are the loops of `loops.py`: conversion to primitive variables, time step, initial
condition, boundary (ghost) cells, fluxes, sources, relaxations, refinement criterion, output fields.
Each loop calls the functions of `model.py` and of the files of the options. pykokkos translates a
kernel to C++ and compiles it for the backend of canoP (OpenMP, CUDA or HIP) at its first use, see
{doc}`kernels`.

## Variables of a model

`variables(dim)` of `physics/<model>/__init__.py` returns:

- `conservative`: names of the conservative variables, in the order of the arrays of canoP (the
  names of the outputs);
- `primitive`: names of the primitive variables (reconstruction, boundary conditions, criteria);
- `derived`: names of the derived fields that `io.write_variables` can add to the outputs;
- `nonconservative`: whether the left and right fluxes of a face differ (non-conservative products).

`params(dim)` of the same file reads the parameters of the model (equation of state, gravity, ...);
`make_params` of `model.py` turns them into the parameter object of the kernels.

## Directory of the physics

canoP reads `physics/` of its sources, or the directory given by `CANOP_PHYSICS_DIR`. canoP studio uses
this to run each campaign with its own versioned copy ({doc}`../user-guide/campaigns`).
