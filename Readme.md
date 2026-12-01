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
  ([Chen 2019](https://www.theses.fr/2019AIXM0380));
- **porousflow**: compressible flow in a porous medium of variable porosity, with the
  Darcy-Forchheimer drag of a Kozeny-Carman permeability;
- **particleflow**: disperse phase of particles (spray) by a quadrature method of moments in
  velocity with two nodes, dragged by a carrier flow.

HLL, HLLC and all-regime fluxes with non-conservative products, MUSCL reconstruction with scalar
limiters, forward Euler or SSP Runge-Kutta 2, viscous and thermal fluxes, gravity, block-based AMR
driven by the jumps of any variable, MPI.

A new initial condition, boundary condition, flux or model is a Python file or directory of
`physics/`: no need to compile canoP again.

## Quick start with canoP studio

canoP studio is a web application to edit the input files, build canoP, run simulations and parameter
studies (each with its versioned physics) and look at the results. It runs in VS Code in the browser
([code-server](https://github.com/coder/code-server)), on a cluster login node or on a Linux or macOS
computer, and serves its tools over MCP to AI agents such as Claude Code (`.mcp.json`, `AGENTS.md`).

```bash
git clone --recurse-submodules https://github.com/canoPdev/canoP.git
cd canoP
tools/install-code-server.sh
```

`tools/install-code-server.sh` installs code-server with the Claude Code and canoP studio extensions,
prepares the Python environment of the studio (a few minutes, once) and starts code-server in the
background. Everything goes into `.local/` of the clone, ignored by git (`--user` installs once for
your account instead). It needs `curl`, Python 3.10 or later and access to the internet.

It prints the address to open, `http://localhost:<port>/`, and the file that holds its password; on
a remote machine, open first the ssh tunnel that it prints (`ssh -L <port>:localhost:<port> <host>`).
In VS Code, the canoP icon of the left bar starts canoP studio, and the Claude panel asks you to log
in once.

code-server keeps running after the terminal or the ssh connection is closed. To start it again, for
example after a reboot of the machine:

```bash
tools/start-code-server.sh
```

The studio builds canoP with the dependencies below; on a cluster, set the environment modules in
its build settings.

## Quick start from the command line

Dependencies: a C++17 compiler, CMake, MPI, HDF5 and Python 3.11 to 3.14 (numpy and pybind11 3.1.0
are installed in a venv when missing); the CUDA toolkit or ROCm for GPUs.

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

## Tests

```bash
cmake -B _build -S . -DCANOP_ENABLE_TESTING=ON ...
cd _build && ctest -L unit && ctest -L regression && ctest -L physics
```

## Citing and licence

See `CITATION.cff`. canoP is distributed under the Apache License 2.0 with LLVM exception
(`LICENSE`).
