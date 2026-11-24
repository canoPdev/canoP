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

* a onephase model: for a single phase,
* a twophase5eq model: for two phases with the so-called 5 equations homogeneous
  equilibrium model (see [Padioleau 2021](https://theses.hal.science/tel-03130146)),
* a twophase7eq model: for two phases with the so-called 7 equations
  Baer-Nunziato model (see [Chen 2019](https://www.theses.fr/2019AIXM0380)).

The three models share one finite volume solver (``src/``, C++ with Kokkos) with the
schemes of canoP-legacy (canoP corrects a few inconsistencies of canoP-legacy, see
``test/regression/README.md``); the physics of the models is written in Python with
[pykokkos](https://github.com/kokkos/pykokkos) (``physics``):

* hyperbolic fluxes: HLL (onephase, twophase7eq), HLLC and all-regime with
  optional low Mach correction (onephase, twophase5eq); as in canoP-legacy each
  face has a left and a right flux, which differ by the non-conservative
  products (volume fraction of twophase5eq, interface terms of twophase7eq),
* MUSCL reconstruction (``space_order = 2``) with the scalar limiters minmod,
  maxmod, mc, smart, superbee, sweby, charm and osher,
* time integration: forward Euler (``time_order = 1``) or Runge-Kutta of order 2
  (SSP, Heun, ``time_order = 2``); canoP-legacy used the MUSCL-Hancock predictor
  for ``time_order = 2``. The rate sources (gravity) are in each stage, the
  instantaneous relaxations (twophase7eq) are applied after the time step.
  Forward Euler with the MUSCL reconstruction is anti-diffusive (the limiter only
  holds it): ``space_order = 2`` goes with ``time_order = 2``,
* viscosity and thermal conductivity fluxes, gravity source term, pressure and
  velocity relaxations (twophase7eq),
* AMR driven by the relative jumps of a variable (``refine_condition``): the criteria of
  canoP-legacy (``m_gradient``, ``any_gradient``, ...) or ``<name>_gradient`` for any variable of
  the model (``P_gradient``, ``T_gradient``, ``ag_gradient``, ...).

The code is organized as follows:

* ``src/scheme``: the finite volume kernels of the solver (slopes, update, Runge-Kutta), the scheme
  options and the limiters (``SchemeOptions.h``);
* ``src/python``: the model as seen by the simulation (``Physics.h``: its variables, its kernels
  of ``physics`` run by the embedded Python interpreter, ``PythonInterpreter.h``);
* ``physics``: the models, written in Python with pykokkos: one directory per model
  (``simulation.model``), with its variables and parameters (``__init__.py``), its physics
  (``model.py``: states, equation of state, conversions, reconstruction, walls) and one directory per
  kind of option of the input file, with one file per value (see Physics of a model below); the
  loops over the cells, faces and octants, written once for every model (``loops.py``). A new model
  is a new directory, without changing nor compiling canoP again;
* ``src/settings``: the parameters of a run and the translation of the canoP-legacy settings;
* ``src/Simulation*.h``: the simulation, independent of the model (its variables are known at run
  time): mesh, ghost cells of the blocks (AMR, MPI), slopes, update of the cells, time integration;
* ``src/canoP.cpp``: the main program, compiled once per dimension (``canoP_2d``, ``canoP_3d``).

Dependencies
============

The code relies on the kalypsso library and on pykokkos, integrated as git submodules (see
Compilation). The other dependencies are MPI, HDF5, CMake, and Python 3.11 to 3.14 with numpy and
pybind11 3.1.0 (h5py for the tools and the tests; pykokkos declares 3.11 to 3.13, canoP also runs
with 3.14). A python3 is enough: when it lacks numpy or pybind11 3.1.0, the first configuration
makes a venv from it in ``.local/python<version>`` (one per version of Python, shared by the build
directories) and installs numpy, h5py and pybind11 3.1.0 there, which needs access to PyPI once.
Where PyPI cannot be reached, give a Python that has them (first python3 of the ``PATH``, or
``-DPython3_EXECUTABLE``), e.g.

```bash
python3 -m venv <venv> && <venv>/bin/pip install numpy h5py pybind11==3.1.0
```

On MacOS  with [HomeBrew](https://brew.sh):

```bash
brew install cmake
brew install open-mpi
brew install hdf5-mpi
brew install libomp
brew install python   # Python >= 3.11 (that of the system is 3.9)
```

The clang of Apple has no OpenMP library: canoP finds the libomp of Homebrew (``brew --prefix
libomp``) and gives it to Kokkos, pykokkos-base and the kernels compiled during the runs
(``OpenMP_ROOT``, or ``-DOpenMP_ROOT=<libomp>`` for another one).

With [Spack](https://spack.readthedocs.io/en/latest/index.html)

```bash
git clone https://github.com/spack/spack.git
cd spack; source share/spack/setup-env.sh
spack install cmake
spack install openmpi
spack install hdf5+hl
```
#load the corresponding modules

On Ruche mesocentre (Paris-Saclay):

```bash
module load gcc/15.1.0/gcc-15.1.0
module load cmake/3.31.9/gcc-15.1.0
module load openmpi/4.1.8/gcc-15.1.0-cuda
module load  hdf5/1.12.1/gcc-15.1.0-openmpi-cuda
module load python/3.14.0/gcc-15.1.0        # python3 (canoP makes its venv from it)
```

The code is version controlled with git on the
[Gitlab](https://gitlab.maisondelasimulation.fr) of Maison de la Simulation.
To clone the project and its submodules:

```bash
git clone --recurse-submodules https://gitlab.maisondelasimulation.fr/canoP/canoP.git
```

Compilation
===========

canoP and pykokkos share one Kokkos runtime: a shared Kokkos library, used by canoP,
kalypsso-core, pykokkos-base (the Python bindings of Kokkos) and the kernels compiled by pykokkos
during the runs. canoP builds them in its build directory (``cmake/pykokkos.cmake``; never the
static Kokkos that kalypsso-core can build: ``KALYPSSO_CORE_KOKKOS_BUILD`` is set to ``OFF``):

* Kokkos (``external/kalypsso-core/external/kokkos``), shared, built and installed at the first
  configuration in ``<build>/_deps/kokkos/install`` (again only when its options change);
* pykokkos-base (``external/pykokkos/base``) with this Kokkos and the pybind11 of the environment,
  during the build, used from ``<build>/_deps/pykokkos-base``. Only the views of canoP are
  compiled: ``LayoutRight``, ranks 1 to 3, no memory traits;
* pykokkos (``external/pykokkos``, pure Python, commit ``a1878c9``: the next ones use Kokkos 5),
  used from the sources.

Configure (with the first python3 of the ``PATH``, or ``-DPython3_EXECUTABLE=<python>``):

```bash
cmake -B _build/ -S . \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=OpenMP \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON
```

Build:

```bash
cmake --build _build/ --parallel 4
```

This will produce two executables, ``_build/src/canoP_2d`` and
``_build/src/canoP_3d``.

On GPUs (Cuda), Kokkos is built with Cuda (and OpenMP, Serial for the host), with the
``nvcc_wrapper`` of Kokkos as the C++ compiler and the architecture of the GPU:

```bash
  -DKALYPSSO_CORE_KOKKOS_BACKEND=Cuda \
  -DCMAKE_CXX_COMPILER=$PWD/external/kalypsso-core/external/kokkos/bin/nvcc_wrapper \
  -DKokkos_ARCH_AMPERE80=ON
```

Other options of this Kokkos: ``-DCANOP_KOKKOS_CMAKE_ARGS="-DKokkos_...=...;..."``. With nvcc, each of the
24 files of view bindings of pykokkos-base needs 4.6 to 5.6 GB (about 3 min): pykokkos-base is built
with 8 jobs (``-DCANOP_PYKOKKOS_BASE_JOBS=<n>``), whatever the jobs of the build. Kokkos refuses
Cuda relocatable device code with a shared library: the configuration applies
``cmake/patches/kalypsso-core-cuda-device-code-in-headers.patch`` to ``external/kalypsso-core`` (its
device functions in its headers), until kalypsso-core has it. Importing pykokkos initializes Kokkos,
which needs a GPU: the kernels of the physics are compiled at the first run on a GPU node (with
nvcc, about 20 to 45 s each), not on a login node. On Ruche: the module ``cuda/13.0.2/none-none`` (it
accepts gcc 15) and the A100 of the partition ``gpua100`` (CUDA 13 does not compile for the V100 of
``gpu`` and ``gpu_test``).

canoP embeds the Python interpreter, gives its arrays to the kernels of
``physics`` without copy, and pykokkos runs them with the Kokkos runtime of canoP.
pykokkos compiles a kernel at its first use and keeps it in ``<build>/pykokkos_cache`` (or
``$CANOP_PYKOKKOS_CACHE``): about 10 s per kernel, a line ``pykokkos: <model>/<kernel> compiled`` in
the log, and about 1 min more the first time for a compiler and Kokkos (``physics/jit.py``: CMake
configured once, a precompiled header, the compiler called directly). The arrays
are given to Python as numpy arrays on the memory of canoP (device memory on a GPU, never read in
Python) and to the kernels as views of that memory space (``canop_cpp.memory_space()``). The random
perturbation of the Rayleigh-Taylor problem (``rayleigh_taylor.randomEnabled``) is not available.

Options:

* ``-DCANOP_ENABLE_TESTING=ON``: unit tests (googletest is downloaded) and regression tests, see
  Tests below;
* ``-DCANOP_BLOCK_TEAM_POLICY=ON``: the kernels over the cells use one Kokkos team per block
  instead of a flat range over all the cells (same results; about 5% faster with OpenMP).

Physics of a model
------------------

A model is a directory ``physics/<model>/``: ``__init__.py`` gives its variables
(``variables(dim)``: names of the conservative and primitive variables, derived output fields,
non-conservative products) and parameters (``params(dim)``), ``model.py`` its physics. The options of
the input file name files of the directory:

| option (section ``physics``) | directory | functions of the file |
|---|---|---|
| ``initial_condition`` | ``initial_conditions/`` | ``initial_state``, ``params`` |
| ``boundary_condition`` | ``boundary_conditions/`` | ``ghost_state``, ``wall_kind``, ``params`` |
| ``refine_condition`` | ``refine_conditions/`` | ``indicator``, ``NEEDS_PRIMITIVE`` |
| ``hyperbolic_flux`` | ``hyperbolic_fluxes/`` | ``riemann`` |
| ``diffusion_flux`` | ``diffusion_fluxes/`` | ``diffusion_flux``, ``inv_dt`` |
| ``relaxation`` | ``relaxations/`` | ``relaxation`` |
| ``source`` | ``sources/`` | ``source`` |

``physics.initial_condition = blast`` is ``initial_conditions/blast.py``. The fluxes, the
relaxation and the source may be ``none`` (their default); a run has one file of each option
(``pressure_velocity_relaxation`` of twophase7eq applies its two relaxations). A new file is a new
value of the option, nothing else to change (``canoP_2d --list`` lists the files).
The functions written with pykokkos (``@pk.function``) are those of ``model.py`` and of the file.
``params(dim)`` reads the parameters in the input file (``get_real``, ...) and returns them by name,
``{"radius": ..., "P0": ...}``: the kernels read them with these names (``ip.radius`` in
``initial_state``, ``bp.P0`` in ``ghost_state``), as those of the model (``params`` of
``physics/<model>/__init__.py``, ``make_params`` of ``model.py``).

pykokkos compiles a kernel with the functions of its file only: canoP assembles the file of each
kernel of a model from ``model.py``, every file of the categories of options it uses and its loop, in
``<build>/pykokkos_cache/sources/<model>/<kernel>_<hash>.py``; the functions of the files are renamed
(``initial_state`` of ``blast.py``: ``initial_state_ic_blast``) and the kernel calls the option of
the run by its index. pykokkos compiles each kernel once per model, at its first use (8 kernels per
model, 1 to 3 min each): a new file, or a change of a file, compiles again the kernels of its
category only. The errors are given at the lines of the files of the physics (``blast.py``,
``model.py``, ``loops.py``), not at those of the assembled file (``physics/jit.py``): syntax errors,
those of pykokkos (an undefined symbol, a construct it cannot translate) and those that only the C++
compiler finds in the generated code (an unknown attribute, a call with wrong arguments, a wrong
type, a construct that pykokkos drops: the line whose names match the statement at the column of the
error, or the name quoted by the compiler; nvcc gives no column: on a GPU, the line is found when the
message quotes a name, compile on the CPU first to find the others), e.g.

    canoP: error: physics (physics): PhysicsSourceError: pykokkos cannot translate the physics:
    File ".../physics/onephase/initial_conditions/blast.py", line 42:
        q.P = ip.P_out+a
     undefined symbol a used

A file of options is in the kernels of its category whatever the option of the run: an error in
``blast.py`` stops the runs of the model with another initial condition too.

canoP reads the physics of ``physics/`` of its sources, or that of the directory given by the
environment variable ``CANOP_PHYSICS_DIR`` (relative: to the directory where canoP starts; the log
prints it, ``Physics is ...``). canoP studio gives each campaign its own copy of the physics, in the
git repository of the campaign, and each run the copy of the commit of its launch
(``tools/trame/README.md``).

Running
=======

To run the program, you need to write a configuration file with
the desired options. Commented examples for every model are available in ``settings/``.
They use the sections and names of canoP-legacy (``simulation``, ``amr``, ``io``, ``param`` and
one section per initial condition), except the options of the physics, in ``physics``; the model is
chosen with ``simulation.model``, the MUSCL limiter with ``simulation.scalar_limiter``.

canoP refines blocks of ``amr.bx`` cells per direction (default 4):
``amr.min_refine`` and ``amr.max_refine`` are cell levels, as in canoP-legacy, and must
be larger than log2(bx).

To run it, go:

    $ srun --ntasks 4 ./canoP_2d settings/settings_onephase_blast.ini

The options available for each model are listed by ``./canoP_2d --list``. At the beginning of a
run canoP prints every parameter it reads, with its value (``; default`` when it is not in the
input file), warns about the parameters of the input file that it does not use (typos, options of
canoP-legacy that canoP does not have) and writes the parameters in each output file (HDF5
attribute ``canop/settings``).

Tests
=====

With ``-DCANOP_ENABLE_TESTING=ON``:

    $ cd _build && ctest -L unit          # unit tests of the variables, limiters and settings
    $ cd _build && ctest -L regression    # short runs compared with reference outputs
    $ cd _build && ctest -L physics       # physical properties (symmetry, conservation)

The regression tests (``test/regression``, they need python3 with numpy and h5py) compare
short runs, cell by cell, with stored outputs of canoP-legacy (uniform meshes) or of canoP itself
(AMR, options canoP-legacy does not have): every flux, limiter, space and time order, boundary
condition, source term and diffusion flux of each model, two-phase states, 2D and 3D. See
``test/regression/README.md`` to add a case or produce the references again.
