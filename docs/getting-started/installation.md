<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Installation

## Dependencies

- a C++17 compiler, CMake, MPI and HDF5 (parallel);
- Python 3.11 to 3.14 with numpy and pybind11 3.1.0 (h5py for the tools and the tests);
- for GPUs: the CUDA toolkit (NVIDIA) or ROCm (AMD).

kalypsso-core (mesh, AMR, I/O), Kokkos, p4est and pykokkos come as git submodules and are built with
canoP.

A `python3` is enough: when it lacks numpy or pybind11 3.1.0, the first configuration makes a venv
from it in `.local/python<version>` (one per Python version, shared by the build directories) and
installs numpy, h5py and pybind11 3.1.0 there, which needs access to PyPI once. Without access to
PyPI, give a Python that has them (first `python3` of the `PATH`, or `-DPython3_EXECUTABLE`):

```bash
python3 -m venv <venv> && <venv>/bin/pip install numpy h5py pybind11==3.1.0
```

On macOS with [Homebrew](https://brew.sh):

```bash
brew install cmake open-mpi hdf5-mpi libomp python
```

Apple clang has no OpenMP library: canoP uses the libomp of Homebrew (`brew --prefix libomp`) for
Kokkos, pykokkos-base and the kernels compiled at run time (`-DOpenMP_ROOT=<libomp>` for another one).

With [Spack](https://spack.readthedocs.io):

```bash
spack install cmake openmpi hdf5+hl
```

On a cluster with environment modules, for example Ruche (Paris-Saclay):

```bash
module load gcc/15.1.0/gcc-15.1.0 cmake/3.31.9/gcc-15.1.0
module load openmpi/4.1.8/gcc-15.1.0-cuda hdf5/1.12.1/gcc-15.1.0-openmpi-cuda
module load python/3.14.0/gcc-15.1.0
```

## Getting the sources

```bash
git clone --recurse-submodules https://github.com/canoPdev/canoP.git
```

## With canoP studio (code-server)

The quickest start is canoP studio in VS Code in the browser (code-server), on a cluster login node or
on a Linux or macOS computer. In the clone:

```bash
tools/install-code-server.sh
```

installs code-server with the Claude Code and canoP studio extensions in `.local/` of the clone,
prepares the Python environment of the studio and starts code-server; later,
`tools/start-code-server.sh` starts it again. The studio then builds and runs canoP from its settings
(environment modules, CMake options, Slurm lines). See {doc}`../user-guide/studio`.

## Building from the command line

canoP and pykokkos share one Kokkos runtime: a shared Kokkos library used by canoP, kalypsso-core,
pykokkos-base (the Python bindings of Kokkos) and the kernels that pykokkos compiles during the runs.
The first configuration of a build directory builds and installs this Kokkos in
`<build>/_deps/kokkos/install` (a few minutes); pykokkos-base is compiled with canoP.

Configure and build for CPUs (OpenMP):

```bash
cmake -B _build -S . \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=OpenMP \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON
cmake --build _build --parallel 8
```

This produces one executable per dimension, `_build/src/canoP_2d` and `_build/src/canoP_3d`.

### GPUs (CUDA)

Kokkos is built with CUDA (and OpenMP and Serial for the host), with the `nvcc_wrapper` of Kokkos as
C++ compiler and the architecture of the GPU:

```bash
cmake -B _build_cuda -S . \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=Cuda \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON \
  -DCMAKE_CXX_COMPILER=$PWD/external/kalypsso-core/external/kokkos/bin/nvcc_wrapper \
  -DKokkos_ARCH_AMPERE80=ON
```

The build needs no GPU. The kernels of the physics are compiled by the first run on a GPU node
(importing pykokkos initializes Kokkos, which needs a GPU): about 20 to 45 s per kernel with nvcc.
Building the view bindings of pykokkos-base with nvcc needs about 5 GB of memory per file: they are
built with 8 jobs (`-DCANOP_PYKOKKOS_BASE_JOBS=<n>`) whatever the parallelism of the build.

### GPUs (HIP)

For AMD GPUs, Kokkos is built with HIP (and OpenMP and Serial for the host), with `hipcc` of ROCm as
C++ compiler and the architecture of the GPU (`AMD_GFX90A` for an MI250X, `AMD_GFX942_APU` for an
MI300A):

```bash
cmake -B _build_hip -S . \
  -DCANOP_KALYPSSO_CORE_BUILD=ON \
  -DKALYPSSO_CORE_KOKKOS_BACKEND=HIP \
  -DKALYPSSO_CORE_BUILD_P4EST=ON \
  -DKALYPSSO_CORE_BUILD_SPDLOG=ON \
  -DCMAKE_CXX_COMPILER=hipcc \
  -DKokkos_ARCH_AMD_GFX90A=ON
```

As with Cuda, the build needs no GPU, the kernels of the physics are compiled with `hipcc` by the
first run on a GPU node (about 15 to 30 s per kernel on an MI250X), and pykokkos-base is built with
8 jobs.

canoP gives the MPI library buffers in GPU memory. On a Cray system (e.g. Adastra), link the GPU
support of cray-mpich and turn it on for the runs:

```bash
module load GCC-GPU-6.0.0    # Adastra: gcc, cray-mpich, ROCm, MI250X (gfx90a)
module load cray-hdf5-parallel cmake cray-python
export CC=gcc
export LDFLAGS="$PE_MPICH_GTL_DIR_amd_gfx90a $PE_MPICH_GTL_LIBS_amd_gfx90a"
export MPICH_GPU_SUPPORT_ENABLED=1
```

On Adastra a job names no partition: the kind of node is a constraint (`--constraint=GENOA` for the
CPUs, `MI250` or `MI300` for the GPUs) and the GPUs are requested per node (`--gpus-per-node`).
canoP studio pre-fills these environments and Slurm lines on Adastra.

### Options

| Option | Effect |
|---|---|
| `CANOP_ENABLE_TESTING` | Unit tests (googletest is downloaded) and regression tests, see {doc}`../developer-guide/tests`. |
| `CANOP_BLOCK_TEAM_POLICY` | Kernels over the cells with one Kokkos team per block instead of a flat range (same results). |
| `CANOP_KOKKOS_CMAKE_ARGS` | Other options of the Kokkos built by canoP, a list: `"-DKokkos_...=...;..."`. |
| `CANOP_PYTHON_VENV` | Make a venv when the Python lacks numpy or pybind11 3.1.0 (default `ON`). |
| `CANOP_VENV_DIR` | Directory of that venv (default `.local/python<version>`). |

### Kernel cache

pykokkos compiles each kernel of the physics at its first use and keeps it in
`<build>/pykokkos_cache` (or `$CANOP_PYKOKKOS_CACHE`): about 10 s per kernel on CPUs, plus about one
minute the first time for the compiler and Kokkos. A change of a file of the physics compiles again
the kernels that use it, see {doc}`../physics-guide/kernels`.
