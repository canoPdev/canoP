<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Writing an option

Each option of the `[physics]` section of the input file is a file of the model:
`physics.initial_condition = blast` is `physics/<model>/initial_conditions/blast.py`. A new file is a
new value of the option; nothing else changes (`canoP_2d --list` lists the files).

| Option | Directory | Functions of the file |
|---|---|---|
| `initial_condition` | `initial_conditions/` | `initial_state`, `params` |
| `boundary_condition` | `boundary_conditions/` | `ghost_state`, `wall_kind`, `params` |
| `refine_condition` | `refine_conditions/` | `indicator`, `NEEDS_PRIMITIVE` |
| `hyperbolic_flux` | `hyperbolic_fluxes/` | `riemann` |
| `diffusion_flux` | `diffusion_fluxes/` | `diffusion_flux`, `inv_dt` |
| `source` | `sources/` | `source` |
| `relaxation` | `relaxations/` | `relaxation` |

The fluxes, the source and the relaxation may be `none`, their default. The signature of each function
is documented in the `__init__.py` of the directory and in the {doc}`reference`; the simplest way to
start is to copy a file of the same directory.

## Parameters

`params(dim)` reads the parameters of the option in the input file and returns them by name. The
kernels read them with these names, as attributes of the parameter argument (`ip` for the initial
conditions, `bp` for the boundary conditions):

```python
from physics.common import get_real
from ..model import *


def params(dim):
    """Parameters read from the input file."""
    res = {}
    res["x_c"] = get_real("blast", "x_c", 0.5)
    res["radius"] = get_real("blast", "radius", 0.25)
    res["P_in"] = get_real("blast", "P_in", 10.0)
    res["P_out"] = get_real("blast", "P_out", 1.0)
    return res
```

`get_real`, `get_int` and `get_string` take a section, a key and the default value. canoP
prints every value read, and canoP studio finds the parameters by running the `params` functions
(the keys may be computed, `get_real(name, a + "_c", 0.5) for a in AXES`).

Describe the parameters in the docstring of the file, one item per key or group of keys:

```python
"""blast: sphere of state (m_in, P_in) in a fluid (m_out, P_out), at rest.

Parameters (section ``[blast]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the sphere;
- ``radius``: radius of the sphere;
- ``m_in``, ``P_in``: density and pressure inside the sphere.
"""
```

canoP studio shows the description of a key when the mouse is over it, and the first paragraph of
the docstring for the value of an option. A key may be written with its section
(``` ``param.gravity_x`` ```) or as a pattern: ``` ``face<f>.m`` ``` for any name part, ``` ``eos_l.*`` ``` for
any end.

## Kernel functions

The functions called by the kernels are written with pykokkos (`@pk.function`), with type annotations,
and use the states and helpers of `model.py` (`Prim`, `Cons`, equation of state, ...):

```python
@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
        q.m = ip.m_in
        q.P = ip.P_in
    else:
        q.m = ip.m_out
        q.P = ip.P_out
    return q
```

pykokkos translates a subset of Python: typed scalars, the classes of `model.py`
(`@pk.classtype`), arithmetic, `if`, `for` over `range`, calls of other `@pk.function`. The file may
define its own helper functions with `@pk.function`; they are visible only in its kernels.

## A new model

A model is a directory of `physics/` with `__init__.py` (`variables(dim)`, `params(dim)`),
`model.py` and the directories of its options; `simulation.model = <directory>` selects it. Copy the
closest model and change its variables, states and equation of state. A model may add `gru.py`, what
it gives to the GRU scheme (`simulation.gru_enabled`): its colour variable `COLOUR` and the functions
`gru_star`, `gru_gravity`, `gru_hydrostatic` and `gru_finish` (see `physics/twophase5eq/gru.py`).
