<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Models

The four models share the finite volume solver of canoP; each one is a directory of `physics/`. The
{doc}`../physics-guide/reference` gives, for each model, its variables, its parameters and every value
of its options with the parameters it reads.

## onephase

Single-phase compressible Euler and Navier-Stokes equations with a Noble-Abel stiffened gas equation of state.

- conservative variables: density `m`, total energy `mE`, momentum `mV_x`, `mV_y` (`mV_z`);
- fluxes: HLL, HLLC, all-regime with an optional low Mach correction;
- viscous and thermal fluxes, gravity.

## twophase5eq

Five-equation model of two phases in mechanical equilibrium (one velocity, one pressure), with the
transport of the volume fraction as a non-conservative product
([Padioleau 2021](https://theses.hal.science/tel-03130146)).

- conservative variables: masses of gas and liquid per unit volume `mg`, `ml`, momentum `mV_x`,
  `mV_y` (`mV_z`), total energy `mE`, volume fraction of the gas `ag`;
- fluxes: HLLC and all-regime, each face with a left and a right flux that differ by the
  non-conservative product;
- viscous and thermal fluxes, gravity;
- the GRU scheme for a sharp interface between the gas and the liquid (below).

## twophase7eq

Seven-equation Baer-Nunziato model: each phase has its velocity, pressure and energy
([Chen 2019](https://www.theses.fr/2019AIXM0380)).

- flux: HLL, with the interface terms as non-conservative products;
- instantaneous pressure and velocity relaxations after each time step (`pressure_relaxation`,
  `velocity_relaxation`, `pressure_velocity_relaxation`);
- viscous and thermal fluxes, gravity.

## porousflow

Compressible flow of a fluid in a porous medium of porosity `eps(x)`, fixed in time: the equations of
onephase for the fluid in the pores, weighted by the porosity, with the pressure term `eps grad P` as
a non-conservative product, and the Darcy-Forchheimer drag of the Kozeny-Carman permeability
`k = eps^3 / ((1 - eps)^2 rp_2C)`. Port of the model PorousFluid of canoP 2.x.

- conservative variables: mass, energy and momentum per unit volume of the medium `em`, `emE`,
  `emV_x`, `emV_y` (`emV_z`), porosity `eps`;
- flux: all-regime on the superficial velocity `eps V`, with the Darcy-Forchheimer drag in the
  interface velocity (`darcy_correction_enabled`) and low Mach corrections;
- Darcy-Forchheimer drag: relaxation `darcy`, solved exactly after the time step (first order in
  time where it acts, exact for any stiffness), or source `darcy`, at each stage as in canoP 2.x;
- source gravity; viscous and thermal fluxes times the porosity;
- examples: a porous block in a channel, the Beavers-Joseph flow over a porous layer, a backward
  facing step whose step is porous, and a shock tube into a porous medium.

## GRU scheme

`simulation.gru_enabled = 1` replaces the scheme by the all-regime GRU scheme (Glimm Random Upwind,
[ghost GRU](https://hal.science/hal-05315640)) for the models with a `gru.py` (`twophase5eq`): the
volume fraction of the gas stays exactly 0 or 1, a sharp interface without numerical mixing.

- First order in space and time (`space_order` and `time_order` are set to 1). The velocity u* and
  pressure P* of each face come from an acoustic solver with one impedance `K max(m c)` of the two
  cells (`param.K`) and the low Mach correction of `param.lowmach_correction_enabled`;
  `physics.hyperbolic_flux` is not used.
- Away from the interface a cell follows the upwind transport at u*, with the pressure work of P*.
  A cell that receives fluid of the other colour takes the state of one of its incoming neighbours,
  or keeps its own, drawn with probabilities proportional to the volumes that enter it. There is
  one sample per time step for all the cells (a low-discrepancy sequence from
  `simulation.gru_omega0`). Mass and energy are conserved exactly away from the interface, in
  expectation at the interface.
- AMR: the transport and the pressure work are conservative at coarse/fine faces. A refined cell
  copies its parent; with `simulation.gru_coarsen = 1` (the default) a coarsened cell crossed by
  the interface takes the state of one of its children, drawn with one sample for all the cells
  (from `simulation.gru_omega0_amr`), so that straight interfaces stay straight. The refinement
  criterion `ag_gradient` keeps the interface in the finest cells: the mesh is adapted at every
  time step and the interface moves by less than a cell per step.
- Gravity (`param.gravity_*`) is in the scheme and well balanced: a fluid at rest in the discrete
  hydrostatic equilibrium, `P(j+1) - P(j) = (m(j) + m(j+1)) / 2 g h` with the density jump on a face,
  stays exactly at rest, with reflective walls and AMR. `physics.source` must be `none`.
- The transport needs `sum_d dt |u*_d| / dx <= 1`: `simulation.cfl <= 0.8` is safe.
- The samples are not saved in the restart files: a restart starts them again.

## Common numerics

- MUSCL reconstruction of the primitive variables with the limiters minmod, maxmod, mc, smart,
  superbee, sweby, charm and osher;
- forward Euler or SSP Runge-Kutta 2; the source terms are applied in each stage, the relaxations
  after the time step;
- refinement criteria: relative jumps of a variable, `<name>_gradient` for any variable of the model
  (`m_gradient`, `P_gradient`, `ag_gradient`, ...) and combinations of them (`any_gradient`).
