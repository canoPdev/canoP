<!--
SPDX-FileCopyrightText: 2025 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/canoP-logo-dark.png">
    <img alt="canoP" src="docs/_static/canoP-logo.png" width="420">
  </picture>
</p>

canoP is a finite volume code for compressible single-phase and two-phase flows on adaptive meshes,
for CPUs and GPUs. The mesh and its adaptive refinement come from the
[kalypsso](https://doi.org/10.1016/j.cpc.2026.110275) library, built on
[p4est](https://github.com/cburstedde/p4est) octrees and [Kokkos](https://github.com/kokkos/kokkos);
the physics of each model is written in Python with [pykokkos](https://github.com/kokkos/pykokkos)
and compiled for the CPU or the GPU at run time.

**Documentation: <https://canop.readthedocs.io>**

[![CI](https://github.com/canoPdev/canoP/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/canoPdev/canoP/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/canop/badge/?version=latest)](https://canop.readthedocs.io)
[![License: Apache-2.0 WITH LLVM-exception](https://img.shields.io/badge/license-Apache--2.0%20WITH%20LLVM--exception-blue)](LICENSE)

## Models

- **onephase**: single-phase Euler and Navier-Stokes equations, Noble-Abel stiffened gas;
- **twophase5eq**: five-equation model of two phases in mechanical equilibrium
  ([Padioleau 2021](https://theses.hal.science/tel-03130146));
- **twophase7eq**: seven-equation Baer-Nunziato model with pressure and velocity relaxations
  ([Chen 2019](https://www.theses.fr/2019AIXM0380)).

HLL, HLLC and all-regime fluxes with non-conservative products, MUSCL reconstruction with scalar
limiters, forward Euler or SSP Runge-Kutta 2, viscous and thermal fluxes, gravity, block-based AMR
driven by the jumps of any variable, MPI.

A new initial condition, boundary condition, flux or model is a Python file or directory of
`physics/`: no need to compile canoP again.

## Quick start

Dependencies: a C++17 compiler, CMake, MPI, HDF5 and Python 3.11 to 3.14 (numpy and pybind11 3.1.0
are installed in a venv when missing); the CUDA toolkit for GPUs.

```bash
git clone --recurse-submodules https://github.com/canoPdev/canoP.git
cd canoP
cmake -B _build -S . \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=OpenMP \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON
cmake --build _build --parallel 8
mpirun -np 4 _build/src/canoP_2d settings/settings_onephase_blast.ini
```

The first run of a model compiles its kernels (about 10 s each, kept in `_build/pykokkos_cache`).
See the documentation for GPUs, the input file and the physics.

## canoP studio

`tools/trame/canop-studio` starts a web application to edit the input files, build canoP, run
simulations and parameter studies (each with its versioned physics), and look at the results. It also
serves its tools over MCP for AI agents (`.mcp.json`, `AGENTS.md`).

## Tests

```bash
cmake -B _build -S . -DCANOP_ENABLE_TESTING=ON ...
cd _build && ctest -L unit && ctest -L regression && ctest -L physics
```

## Citing and licence

See `CITATION.cff`. canoP is distributed under the Apache License 2.0 with LLVM exception
(`LICENSES/`).
