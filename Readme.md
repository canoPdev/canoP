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
<!--
* a bifluid7eq model: for two phases with the so-called 7 equations
  Baer-Nunziato model (see [Chen 2019](https://www.theses.fr/2019AIXM0380)).
-->

Dependencies
============

The code relies on the kalypsso library that is integrated as a git
submodule. The only other dependencies are MPI, HDF5, CMake, and cuda/rocM for GPUs.

On MacOS  with [HomeBrew](https://brew.sh):

    $ brew install cmake
    $ brew install open-mpi
    $ brew install hdf5-mpi

With [Spack](https://spack.readthedocs.io/en/latest/index.html)

    $ git clone https://github.com/spack/spack.git
    $ cd spack; source share/spack/setup-env.sh
    $ spack install cmake
    $ spack install openmpi
    $ spack install hdf5+hl
#load the corresponding modules

On Ruche mesocentre (Paris-Saclay) for GPU:

    $ module load gcc/15.1.0/gcc-15.1.0
    $ module load cmake/3.31.9/gcc-15.1.0
    $ module load openmpi/4.1.8/gcc-15.1.0-cuda
    $ module load  hdf5/1.12.1/gcc-15.1.0-openmpi-cuda
    $ module load cuda/13.0.2/none-none 

The code is version controled with git on the
[Gitlab](https://gitlab.maisondelasimulation.fr) of Maison de la Simulation.
To clone the project and its submodules:

    $ git clone --recurse-submodules https://gitlab.maisondelasimulation.fr/canoP/canoP.git

Compilation (GPU example)
=========================

The app uses CMake for the compilation:

    $ cmake -B _build/cuda -S .  \
      -DCANOP_KALYPSSO_CORE_BUILD:BOOL=ON   \
      -DKALYPSSO_CORE_KOKKOS_BUILD:BOOL=ON  \  
      -DKALYPSSO_CORE_KOKKOS_BACKEND=Cuda   \ 
      -DKALYPSSO_CORE_BUILD_P4EST:BOOL=ON   \
      -DKALYPSSO_CORE_BUILD_SPDLOG=ON       \
      -DKokkos_ARCH_AMPERE80=ON 
    $ cmake --build _build/cuda -j 4

This will produce an executable in ``_build/cuda/src/model-to-use/app/canoP`` 

Running
=======

To run the program, you need to write a configuration file with
the desired options. A couple of commented examples are available in ``_build/cuda/src/model-to-use/app``.

To run it, go:

    $ srun -ntasks 4 ./canoP test-to-use.ini

