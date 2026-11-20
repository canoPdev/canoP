# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The models of canoP, written in Python with pykokkos: physics/<model>/.

canoP (src/python/Physics.h) starts the interpreter, calls make_physics() once per run, then the
methods of the returned object with numpy arrays on its memory (no copy):
[octant][variable][cell], cell = i + n (j + n k).

- <model>/: one directory per model (simulation.model): __init__.py (its variables and parameters),
  model.py (states, equation of state, conversions, reconstruction, walls) and one directory per
  kind of option of the input file, with one file per value: initial_conditions,
  boundary_conditions, refine_conditions, hyperbolic_fluxes, diffusion_fluxes, sources,
  relaxations. A new file is a new value of the option, a new directory a new model;
- loops.py: the loops over the cells, faces and octants (the kernels launched by canoP), written
  once for every model;
- common.py: options and parameters of a run, files of the kernels (assembled from model.py, the
  files of the options and the loop), launch of the kernels;
- jit.py: compilation of the kernels by pykokkos without CMake for each kernel, with a
  precompiled header (about 10 s per kernel instead of 3 min on a shared file system).

pykokkos uses the Kokkos runtime of canoP (same shared library): canoP initializes and finalizes
Kokkos, pykokkos must not finalize it at the exit of the interpreter.
"""
import atexit
import gc
import os

import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

# the kernels compiled by pykokkos, shared by the runs (instead of ./.pykokkos)
_module_setup.BASE_DIR = os.environ.get("CANOP_PYKOKKOS_CACHE", os.path.abspath(".pykokkos"))

# faster compilation of the kernels (jit.py: compiler called directly, precompiled header)
from physics import jit as _jit  # noqa: E402

_jit.install()

atexit.unregister(pk.finalize)
atexit.unregister(pk.cleanup)

_objects = []


def _check(model):
    from physics.common import models
    if model not in models():
        raise ValueError("simulation.model = %s: no directory physics/%s (models: %s)"
                         % (model, model, ", ".join(models())))


def model_names():
    """the models: the directories of physics with a model.py"""
    from physics.common import models
    return models()


def list_options(model, dim):
    """the options of a model and their valid values: [(option, values)] (canoP --list)"""
    from physics.common import list_options as options
    _check(model)
    return options(model, dim)


def make_physics(model, dim, bx, xmin, length, periodic, scaling):
    """the physics of a model (host object), for a domain [xmin, xmin + length]"""
    from physics.common import Physics
    _check(model)
    physics = Physics(model, dim, bx, list(xmin), list(length), list(periodic), scaling)
    _objects.append(physics)
    return physics


def shutdown():
    """release the views of pykokkos before canoP finalizes Kokkos"""
    _objects.clear()
    gc.collect()
    pk.cleanup()
    gc.collect()
