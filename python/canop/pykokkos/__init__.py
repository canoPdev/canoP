# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physics of the models written with pykokkos (simulation.physics = pykokkos).

canoP (src/physics/PykokkosPhysics.h) starts the interpreter, calls make_physics() once per run,
then the methods of the returned object with numpy arrays on its memory (no copy):
[octant][variable][cell], cell = i + n (j + n k). Each model has a file of kernels (pykokkos
compiles the kernels of a file with the functions and classes of the same file) and a host class
that reads the parameters and launches the kernels.

pykokkos uses the Kokkos runtime of canoP (same shared library): canoP initializes and finalizes
Kokkos, pykokkos must not finalize it at the exit of the interpreter.
"""
import atexit
import gc
import importlib
import os

import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

# the kernels compiled by pykokkos, shared by the runs (instead of ./.pykokkos)
_module_setup.BASE_DIR = os.environ.get("CANOP_PYKOKKOS_CACHE", os.path.abspath(".pykokkos"))

atexit.unregister(pk.finalize)
atexit.unregister(pk.cleanup)

#: the models with a physics written with pykokkos
MODELS = {"monofluid": "canop.pykokkos.monofluid", "bifluid5eq": "canop.pykokkos.bifluid5eq",
          "bifluid7eq": "canop.pykokkos.bifluid7eq"}

_objects = []


def make_physics(model, dim, bx, xmin, length, periodic, scaling):
    """the physics of a model (host object), for a domain [xmin, xmin + length]"""
    if model not in MODELS:
        raise ValueError("the model %s has no physics written with pykokkos (models: %s)"
                         % (model, ", ".join(sorted(MODELS))))
    module = importlib.import_module(MODELS[model])
    physics = module.Physics(dim, bx, list(xmin), list(length), list(periodic), scaling)
    _objects.append(physics)
    return physics


def shutdown():
    """release the views of pykokkos before canoP finalizes Kokkos"""
    _objects.clear()
    gc.collect()
    pk.cleanup()
    gc.collect()
