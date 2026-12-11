<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# The input file

The input file is an ini file. Keys are case insensitive; comments start with `;` or `#`. The
examples of `settings/` cover every model:

```ini
[simulation]
model = onephase
tmax = 0.3
cfl = 0.5
space_order = 2
time_order = 2
scalar_limiter = minmod

[amr]
min_refine = 4
max_refine = 8
bx = 8
epsilon_refine = 0.005
epsilon_coarsen = 0.01

[io]
output_prefix = onephase_blast
save_count = 50

[physics]
initial_condition = blast
boundary_condition = neuman
refine_condition = any_gradient
hyperbolic_flux = hllc

[blast]
radius = 0.1
P_in = 10.0
```

{doc}`../_generated/parameters` lists every key with its type and default value.

## Sections

`[simulation]`
: The model (a directory of `physics/`), the time interval and the numerical scheme: CFL number,
  first or second order in space (MUSCL reconstruction of the primitive variables with a scalar
  limiter) and in time (forward Euler or SSP Runge-Kutta 2). Use `time_order = 2` with
  `space_order = 2`: forward Euler with the MUSCL reconstruction is only held by the limiter.
  `gru_enabled = 1` selects the GRU scheme, for a sharp interface between two fluids (see
  {doc}`models`).

`[amr]`
: The mesh: a brick of `ntree_x` x `ntree_y` (x `ntree_z`) trees of length `ltree`, each one refined
  into blocks of `bx`<sup>dim</sup> cells (`by` and `bz` equal `bx`: the cells are cubic).
  `min_refine` and `max_refine` are levels of **cells**: a block of 8<sup>dim</sup> cells at cell
  level 7 is an octant at level 4. They must be at least log2(`bx`); `min_refine = max_refine` gives
  a uniform mesh. A cell is refined when the refinement criterion of the model
  (`physics.refine_condition`) exceeds `epsilon_refine` and coarsened below `epsilon_coarsen`.
  `periodic_x` (`_y`, `_z`) makes a direction periodic.

`[io]`
: The outputs: prefix, number of outputs over the run, derived fields to write, restart.

`[physics]`
: The options of the model. Each value is a file of the model, for example
  `initial_condition = blast` is `physics/<model>/initial_conditions/blast.py`:

  | Key | Directory of the model | Default |
  |---|---|---|
  | `initial_condition` | `initial_conditions/` | `none` |
  | `boundary_condition` | `boundary_conditions/` | `neuman` |
  | `refine_condition` | `refine_conditions/` | `any_gradient` |
  | `hyperbolic_flux` | `hyperbolic_fluxes/` | `none` |
  | `diffusion_flux` | `diffusion_fluxes/` | `none` |
  | `source` | `sources/` | `none` |
  | `relaxation` | `relaxations/` | `none` |

  `none` turns a flux, a source or a relaxation off.

Other sections
: The parameters of the model (equation of state, gravity, ...) and those of each option, in a
  section named after the option (`[blast]`, `[poiseuille]`, ...). They are listed per model in the
  {doc}`../physics-guide/reference`.

## Checking an input file

- `canoP_2d --list` lists the models and the values of their options.
- At the start of a run canoP prints every parameter it reads and warns about the keys it never
  reads.
- canoP studio shows, for each key, its type, its default value and the valid values of the options,
  and flags the unknown keys ({doc}`studio`).
