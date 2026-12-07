<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# 1. Build canoP

The left panel of canoP studio holds its settings, in two parts: **Code and build** (what is built,
with which environment, and where) and **Execution** (how the runs are launched). This page goes
through their choices, then builds canoP once.

## The Code and build panel

```{image} images/build-code-panel.webp
:alt: The Code and build panel of canoP studio
:width: 300px
:class: tuto-side
```

**canoP sources** is the clone the studio runs from. **Build directory** is empty by default:
`<sources>/_build`. Each variant (Kokkos backend and architectures) has its own directory: the OpenMP
build in `_build`, a Cuda build for an A100 in `_build_cuda_ampere80`, so that switching the backend
keeps both builds.

**Dimension** chooses the executable, `canoP_2d` or `canoP_3d`; a build compiles the one chosen. The
model (`onephase`, `twophase5eq`, `twophase7eq`, `porousflow`) is not chosen here but in the input file
(`simulation.model`): the physics is written in Python and compiled at run time, so a new model,
initial condition or flux needs no new build of canoP.

**Kokkos backend**: OpenMP for the CPUs, Cuda for NVIDIA GPUs, HIP for AMD GPUs. **CPU
architecture** (and, for Cuda and HIP, the architecture of the GPU of the runs, e.g. `AMPERE80` for
an A100, `AMD_GFX90A` for an MI250X) is passed to Kokkos; *none* leaves the choice to the compiler.

**Environment (modules…)** are the shell lines run before the build and before each run: they load
a C++17 compiler, CMake, MPI, HDF5 and a Python 3.11 or later. **CMake options** are added to the
configuration. Both, the Slurm options of the runs and the GPU architecture belong to the backend:
switching from OpenMP to Cuda shows those of Cuda, and back. The studio sets the backend and architectures of Kokkos
itself and removes them from the CMake options.

**Build on**: *this node* runs the build on the node of the studio (the login node); *a compute
node* submits a Slurm job of one task with **Build jobs** cores, with the **Slurm options of the
build**.
A Cuda or HIP build needs no GPU. On a shared login node, prefer the compute node.

**Configure** runs CMake only; **Build** configures when needed and compiles; **Empty the build
directory** deletes the build of this variant (CMake configuration included). **Executable** shows
the executable once it exists.

## The first build

Click **Build**. With *a compute node*, the studio submits the job and the top bar shows
`build: pending`, then `build: running`; a message tells when it ends. The first build of a clone
takes longer than the next ones: canoP builds its own Kokkos (shared library), pykokkos-base and
pykokkos, and, when the Python of the environment lacks numpy, h5py or pybind11 3.1.0, makes its
Python environment `<sources>/.local/python<version>` with pip, which needs access to the internet
from the node of the build. On a cluster, the first build took about ten minutes on 8 cores of a
compute node; the next builds only compile what changed.

The **Log** tab, **Build**, follows the log while it is written; the menu also gives the logs of
the previous builds, and **Search** finds a word or a regular expression in the log:

```{image} images/build-log.webp
:alt: The log of the build in the Log tab
:width: 100%
```

When a build fails, the error is in this log: an environment line to fix (a module that does not
exist), a missing dependency found by CMake, or an error of the compiler.

## The Execution panel

```{image} images/build-execution-panel.webp
:alt: The Execution panel of canoP studio, with the launcher sbatch
:width: 300px
:class: tuto-side
```

**Launcher**: *direct* runs canoP on the node of the studio, for short runs; *mpirun* runs it
there with MPI (`mpirun -np`); *srun* starts it through Slurm and waits for its allocation; *sbatch*
submits a Slurm job with the **Slurm options of the runs** of the backend, which runs canoP with
`srun`. The panel then lists the partitions of the cluster (`sinfo`), with their time limit and
nodes.

**MPI processes** × **OpenMP threads** are the cores of a run; 0 threads leaves `OMP_NUM_THREADS`
unset, so that OpenMP takes every core it sees: with *direct* on a login node, set a few threads.
**Extra arguments** are added to the command line of canoP.

**Safeguards of the campaigns run by an agent**: an AI agent that drives the studio through its MCP
tools (Claude Code, for example) cannot submit more runs, nodes, cores, GPUs or core-hours than
these limits without asking you; only you can change them.

Next: {doc}`run`.
