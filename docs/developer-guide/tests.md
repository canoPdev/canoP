<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Tests

Configure with `-DCANOP_ENABLE_TESTING=ON`, then:

```bash
cd _build
ctest -L unit          # variables, limiters, settings (googletest)
ctest -L regression    # short runs compared with reference outputs
ctest -L physics       # physical properties: symmetry, conservation, exact drag
```

The regression and physics tests need `python3` with numpy and h5py.

## Regression tests

`test/regression` runs short cases and compares them cell by cell with stored reference outputs
(`test/regression/references/`). The cases cover every flux, limiter, space and time order, boundary
condition, source term and diffusion flux of each model, the initial conditions and relaxations of
the model particleflow, two-phase states, uniform and adaptive meshes, in 2D and 3D.
`test/regression/cases.py` lists them; `test/regression/README.md` explains how to add a case and
produce its reference.

## Continuous integration

`.github/workflows/ci.yml` runs on GitHub Actions for each pull request and each push to `main` (not
for a push that changes the documentation alone); its check, `Build and tests (OpenMP)`, is required
to merge into `main` (see `CONTRIBUTING.md`). It is a build of canoP for CPUs (OpenMP) on Ubuntu
24.04 with gcc, OpenMPI and HDF5, then all the tests (unit, regression, physics), a skipped test
counting as a failure. ccache keeps the compilations from one run to the next, and the kernels of
the physics compiled by pykokkos are kept too (57 kernels, about 5 minutes to compile): a run takes a
few minutes, about 15 without these caches. A failed test is reported as an annotation of the run,
and the logs and input files of its runs of canoP are kept for 7 days as an artifact of the run
(`logs`).
The GitHub runners have no GPU: the Cuda and HIP builds and the GPU runs are not tested there.

## Code quality

The hooks of `.pre-commit-config.yaml` check the formatting of the C++ (clang-format) and CMake files,
pylint on the Python of `physics/`, `tools/` and `test/` (configuration `.pylintrc`), the spelling
(typos) and the licence headers (REUSE).
