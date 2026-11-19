<!--
SPDX-FileCopyrightText: 2025 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!--
![C/C++ build](https://github.com/canoP-dev/canoP-public/actions/workflows/ci.yaml/badge.svg?branch=main)
-->

canoP
=====

canoP is a computational fluid dynamic(CFD) code leveraging the [kalypsso](https://doi.org/10.1016/j.cpc.2026.110275)
library for adaptive mesh refinement (with [p4est](https://github.com/cburstedde/p4est)) on heteregeneous massively parallel architectures (with [kokkos](https://github.com/kokkos)) to simulate multiphase flows. It currently implements:

* a monofluid model: for a single phase,
* a bifluid5eq model: for two phases with the so-called 5 equations homogeneous
  equilibrium model (see [Padioleau 2021](https://theses.hal.science/tel-03130146)),
* a bifluid7eq model: for two phases with the so-called 7 equations
  Baer-Nunziato model (see [Chen 2019](https://www.theses.fr/2019AIXM0380)).

The three models share one finite volume solver (``src/``) with the
schemes of canoP-legacy (canoP corrects a few inconsistencies of canoP-legacy, see
``test/regression/README.md``):

* hyperbolic fluxes: HLL (monofluid, bifluid7eq), HLLC and all-regime with
  optional low Mach correction (monofluid, bifluid5eq); as in canoP-legacy each
  face has a left and a right flux, which differ by the non-conservative
  products (volume fraction of bifluid5eq, interface terms of bifluid7eq),
* MUSCL reconstruction (``space_order = 2``) with the scalar limiters minmod,
  maxmod, mc, smart, superbee, sweby, charm and osher,
* time integration: forward Euler (``time_order = 1``) or Runge-Kutta of order 2
  (SSP, Heun, ``time_order = 2``); canoP-legacy used the MUSCL-Hancock predictor
  for ``time_order = 2``. The rate sources (gravity) are in each stage, the
  instantaneous relaxations (bifluid7eq) are applied after the time step.
  Forward Euler with the MUSCL reconstruction is anti-diffusive (the limiter only
  holds it): ``space_order = 2`` goes with ``time_order = 2``,
* viscosity and thermal conductivity fluxes, gravity source term, pressure and
  velocity relaxations (bifluid7eq),
* AMR driven by the relative jumps of a variable (``refine_condition``): the criteria of
  canoP-legacy (``m_gradient``, ``any_gradient``, ...) or ``<name>_gradient`` for any variable of
  the model (``P_gradient``, ``T_gradient``, ``ag_gradient``, ...).

The code is organized as follows:

* ``src/models``: the models (one class each, see ``Monofluid.h`` for the interface), with the
  registry of their variables (``Variables.h``: names, vectors, output fields, refinement
  criteria, compile time checks of the interface);
* ``src/scheme``: the finite volume kernels (one file each: slopes, fluxes, fluxes of the domain
  faces, update, Runge-Kutta, sources, time step, refinement flags);
* ``src/init``: the initial conditions of each model (``<Model>Problems.h``, one class per
  problem) and the boundary conditions (``BoundaryConditions.h``: ghost cells and ghost face
  states, for every model);
* ``src/settings``: the parameters of a run and the translation of the canoP-legacy settings;
* ``src/physics``: the physics of a model as seen by the solver (``Physics.h``): the C++ kernels
  above (``CppPhysics.h``) or kernels written in Python with pykokkos (``PykokkosPhysics.h``);
* ``python/canop/pykokkos``: the physics of each model written with pykokkos (one file of kernels
  per model, ``<model>_kernels.py``, and its host side, ``<model>.py``);
* ``src/SolverFiniteVolume*``: the solver, compiled once per model and dimension: mesh, ghost
  cells of the blocks (AMR, MPI), slopes, update of the cells, time integration; the kernels that
  know the model go through ``src/physics``.

Dependencies
============

The code relies on the kalypsso library that is integrated as a git
submodule. The only other dependencies are MPI, HDF5, CMake, and cuda/rocM for GPUs.

On MacOS  with [HomeBrew](https://brew.sh):

```bash
brew install cmake
brew install open-mpi
brew install hdf5-mpi
brew install libomp
```
With [Spack](https://spack.readthedocs.io/en/latest/index.html)

```bash
git clone https://github.com/spack/spack.git
cd spack; source share/spack/setup-env.sh
spack install cmake
spack install openmpi
spack install hdf5+hl
```
#load the corresponding modules

On Ruche mesocentre (Paris-Saclay) for GPU:

```bash
module load gcc/15.1.0/gcc-15.1.0
module load cmake/3.31.9/gcc-15.1.0
module load openmpi/4.1.8/gcc-15.1.0-cuda
module load  hdf5/1.12.1/gcc-15.1.0-openmpi-cuda
module load cuda/13.0.2/none-none
```

The code is version controlled with git on the
[Gitlab](https://gitlab.maisondelasimulation.fr) of Maison de la Simulation.
To clone the project and its submodules:

```bash
git clone --recurse-submodules https://gitlab.maisondelasimulation.fr/canoP/canoP.git
```

Compilation (GPU example)
=========================

Configure the project:

```bash
cmake -B _build/ -S . \
  -DCMAKE_CXX_COMPILER=$PWD/external/kalypsso-core/external/kokkos/bin/nvcc_wrapper \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=Cuda \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON \
  -DKokkos_ARCH_AMPERE80=ON
```

With Cuda, Kokkos needs its ``nvcc_wrapper`` as the C++ compiler (nvcc for the device code, the
``g++`` of the environment for the rest). kalypsso-core builds Kokkos as a static library with
relocatable device code (its device functions are compiled in its own files). On Ruche, CUDA 13
accepts gcc 15 and compiles for the A100 (``Kokkos_ARCH_AMPERE80``, partition ``gpua100``), not for
the V100 of the partitions ``gpu`` and ``gpu_test``.

Build:

```bash
cmake --build _build/ --parallel 4
```

This will produce two executables, ``_build/src/canoP_2d`` and
``_build/src/canoP_3d``.

Options:

* ``-DCANOP_ENABLE_TESTING=ON``: unit tests (googletest is downloaded) and regression tests, see
  Tests below;
* ``-DCANOP_BLOCK_TEAM_POLICY=ON``: the kernels over the cells use one Kokkos team per block
  instead of a flat range over all the cells (same results; about 5% faster with OpenMP, to be
  benchmarked on GPU);
* ``-DCANOP_ENABLE_PYKOKKOS=ON``: the physics written in Python with pykokkos, see below.

Physics written with pykokkos
-----------------------------

With ``simulation.physics = pykokkos`` the kernels that know the model (initial and boundary
conditions, primitive variables and equations of state, stable time step, hyperbolic and diffusion
fluxes, source terms, relaxations, refinement criteria) are those of ``python/canop/pykokkos``,
written in Python with [pykokkos](https://github.com/kokkos/pykokkos); the solver (mesh, AMR, MPI,
slopes, update, Runge-Kutta) stays in C++. canoP embeds the Python interpreter, gives its arrays to
the kernels without copy, and pykokkos runs them with the Kokkos runtime of canoP. The kernels are
ports of the C++ ones with the same operations: the results are identical, bit for bit. pykokkos
compiles a kernel at its first use (about 30 s each, the first run of a model takes a few minutes)
and keeps it in ``<build>/pykokkos_cache`` (or ``$CANOP_PYKOKKOS_CACHE``).

It needs the pykokkos version that uses Kokkos 4.7.1 (commit ``a1878c9``, the next ones use
Kokkos 5), Python 3.11 to 3.13 with pybind11 3.1.0, numpy and h5py, and one shared Kokkos library
for canoP and pykokkos:

    $ cmake -S kokkos -B build-kokkos -DBUILD_SHARED_LIBS=ON -DKokkos_ENABLE_OPENMP=ON \
        -DKokkos_ENABLE_SERIAL=ON -DCMAKE_INSTALL_PREFIX=<kokkos>   # external/kalypsso-core/external/kokkos
    $ cd pykokkos && python install_base.py install -- -DENABLE_INTERNAL_KOKKOS=OFF \
        -DKokkos_ROOT=<kokkos> -DENABLE_LAYOUTS=ON -DENABLE_MEMORY_TRAITS=OFF -DENABLE_VIEW_RANKS=3 \
        -DENABLE_OPENMP=ON -DENABLE_SERIAL=ON -DENABLE_CUDA=OFF -DENABLE_THREADS=OFF
    $ pip install --no-deps -e pykokkos
    $ cmake -S . -B _build_pk -DCANOP_ENABLE_PYKOKKOS=ON -DCANOP_KALYPSSO_CORE_BUILD=ON \
        -DKALYPSSO_CORE_KOKKOS_BUILD=OFF -DKALYPSSO_CORE_KOKKOS_BACKEND=OpenMP -DKokkos_ROOT=<kokkos> \
        -DPython3_EXECUTABLE=<python> -DPython3_LIBRARY=<libpython3.x.so> -DPython3_INCLUDE_DIR=<...>

The arrays are given to Python as numpy arrays: host memory only for now (OpenMP). The random
perturbation of the Rayleigh-Taylor problem (``rayleigh_taylor.randomEnabled``) is not available.

Running
=======

To run the program, you need to write a configuration file with
the desired options. Commented examples for every model are available in ``settings/``.
They use the sections and names of canoP-legacy (``simulation``, ``amr``, ``io``,
``callback``, ``param`` and one section per initial condition); the model is chosen
with ``simulation.model``.

canoP refines blocks of ``amr.bx`` cells per direction (default 4):
``amr.min_refine`` and ``amr.max_refine`` are cell levels, as in canoP-legacy, and must
be larger than log2(bx).

To run it, go:

    $ srun --ntasks 4 ./canoP_2d settings/settings_monofluid_blast.ini

The options available for each model are listed by ``./canoP_2d --list``. At the beginning of a
run canoP prints every parameter it reads, with its value (``; default`` when it is not in the
input file), warns about the parameters of the input file that it does not use (typos, options of
canoP-legacy that canoP does not have) and writes the parameters in each output file (HDF5
attribute ``canop/settings``).

Tests
=====

With ``-DCANOP_ENABLE_TESTING=ON``:

    $ cd _build && ctest -L unit          # unit tests of the models, limiters and settings
    $ cd _build && ctest -L regression    # short runs compared with reference outputs
    $ cd _build && ctest -L physics       # physical properties (symmetry, conservation)
    $ cd _build && ctest -L pykokkos      # regression cases with simulation.physics = pykokkos

The regression tests (``test/regression``, they need python3 with numpy and h5py) compare
short runs, cell by cell, with stored outputs of canoP-legacy (uniform meshes) or of canoP itself
(AMR, options canoP-legacy does not have): every flux, limiter, space and time order, boundary
condition, source term and diffusion flux of each model, two-phase states, 2D and 3D. See
``test/regression/README.md`` to add a case or produce the references again.
