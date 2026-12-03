<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Kernels and compilation

## Assembly

pykokkos compiles a kernel from the functions of a single file. For each kernel of a model, canoP
assembles one file from `model.py`, every file of the option categories that the kernel uses, and its
loop of `loops.py`, in `<build>/pykokkos_cache/sources/<model>/<kernel>_<hash>.py`. The functions of
the option files are renamed (`initial_state` of `blast.py` becomes `initial_state_ic_blast`) and the
kernel calls the option of the run through its index. A file of options is therefore in the kernels of
its category whatever the option of the run: an error in `blast.py` stops the runs of the model with
another initial condition too. The kernels of the GRU scheme (`gru_*_kernel`, with `gru.py` of the
model) are assembled only for the runs with `simulation.gru_enabled = 1`.

## Compilation and cache

pykokkos compiles each kernel at its first use and keeps it in `<build>/pykokkos_cache` (or
`$CANOP_PYKOKKOS_CACHE`), keyed by the text of the assembled file: a new file or a change of a file
compiles again only the kernels that contain it, and runs that use the same physics share the compiled
kernels. `physics/jit.py` configures CMake once per compiler and options, uses a precompiled header
and calls the compiler directly: about 10 s per kernel on CPUs, plus about one minute the first time.
Each compilation prints `pykokkos: <model>/<kernel> compiled` in the log.

On GPUs the kernels are compiled by nvcc (Cuda) or hipcc (HIP) during the first run on a GPU node
(about 20 to 45 s each with nvcc).

## Errors

The errors are reported at the lines of the files of the physics, not at those of the assembled file:
syntax errors, translation errors of pykokkos (an undefined symbol, a construct it cannot translate)
and errors that only the C++ compiler finds in the generated code (unknown attribute, wrong arguments
or types). For example:

```text
canoP: error: physics (physics): PhysicsSourceError: pykokkos cannot translate the physics:
File ".../physics/onephase/initial_conditions/blast.py", line 42:
    q.P = ip.P_out+a
 undefined symbol a used
```

nvcc gives no column: on a GPU, the line is found when the message quotes a name. Compile on the CPU
first to locate the other errors.

## Memory and runtime

pykokkos uses the Kokkos runtime of canoP (the same shared library): canoP initializes and finalizes
Kokkos. The arrays of canoP are given to the kernels as views of its memory space, never copied; on a
GPU they are device memory and are not read from Python.
