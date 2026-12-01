<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# canoP

canoP is a finite volume code for compressible single-phase and two-phase flows on adaptive meshes.
It runs on CPUs and GPUs: the mesh and its adaptive refinement come from the
[kalypsso](https://doi.org/10.1016/j.cpc.2026.110275) library, built on
[p4est](https://github.com/cburstedde/p4est) octrees and [Kokkos](https://github.com/kokkos/kokkos).
The physics of each model is written in Python with [pykokkos](https://github.com/kokkos/pykokkos)
and compiled for the CPU or the GPU at run time.

Models:

- **onephase**: single-phase Euler and Navier-Stokes equations, Noble-Abel stiffened gas;
- **twophase5eq**: five-equation homogeneous model of two phases in mechanical equilibrium
  ([Padioleau 2021](https://theses.hal.science/tel-03130146));
- **twophase7eq**: seven-equation Baer-Nunziato model with pressure and velocity relaxations
  ([Chen 2019](https://www.theses.fr/2019AIXM0380));
- **porousflow**: compressible flow in a porous medium of variable porosity, with the
  Darcy-Forchheimer drag of a Kozeny-Carman permeability;
- **particleflow**: disperse phase of particles (spray) by a quadrature method of moments in
  velocity with two nodes, dragged by a carrier flow.

Numerics: HLL, HLLC and all-regime fluxes with non-conservative products, MUSCL reconstruction with
scalar limiters, forward Euler or SSP Runge-Kutta 2, viscous and thermal fluxes, gravity, block-based
AMR driven by the jumps of any variable, MPI.

canoP studio, a web application, edits the input files, builds canoP, runs simulations and parameter
studies, versions their physics and shows the results.

```{toctree}
:caption: Getting started
:maxdepth: 2

getting-started/installation
getting-started/running
```

```{toctree}
:caption: Tutorial
:maxdepth: 2

tutorial/index
```

```{toctree}
:caption: User guide
:maxdepth: 2

user-guide/input-file
_generated/parameters
user-guide/models
user-guide/studio
user-guide/campaigns
```

```{toctree}
:caption: Physics guide
:maxdepth: 2

physics-guide/overview
physics-guide/writing-options
physics-guide/kernels
physics-guide/reference
```

```{toctree}
:caption: Developer guide
:maxdepth: 2

developer-guide/architecture
developer-guide/cpp-api
developer-guide/tests
developer-guide/documentation
```
