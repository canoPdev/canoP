<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Models

The five models share the finite volume solver of canoP; each one is a directory of `physics/`. The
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
- viscous and thermal fluxes, gravity.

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

## particleflow

Disperse phase of particles (spray), described by the moments of its velocity distribution up to
the third order and closed by two velocity nodes (quadrature method of moments, QMOM), dragged
towards the velocity of a carrier flow given in each cell (one-way coupling). Ported from the model
`particlefluid` of canoP legacy.

- conservative variables: moments `M0`, `M1_x`, `M1_y` (`M1_z`), `M2_xx`, `M2_xy`, `M2_yy` (`M2_xz`,
  `M2_yz`, `M2_zz`), `M3_x`, `M3_y` (`M3_z`), carrier velocity `Uf_x`, `Uf_y` (`Uf_z`); primitive
  variables: the nodes `n1`, `n2`, `V1_*`, `V2_*`;
- flux: kinetic, upwinded node by node; at second order in space only the densities of the nodes
  are reconstructed (quasi-second order), which keeps the moments realizable within the CFL
  condition;
- after each time step, the moments are projected on the two nodes, then the drag towards the
  carrier velocity with gravity, the gravity alone or the drag with a BGK relaxation of the
  velocities is integrated exactly on the moments over the time step (relaxations `reprojection`,
  `drag`, `gravity`, `drag_bgk`).

## Common numerics

- MUSCL reconstruction of the primitive variables with the limiters minmod, maxmod, mc, smart,
  superbee, sweby, charm and osher;
- forward Euler or SSP Runge-Kutta 2; the source terms are applied in each stage, the relaxations
  after the time step;
- refinement criteria: relative jumps of a variable, `<name>_gradient` for any variable of the model
  (`m_gradient`, `P_gradient`, `ag_gradient`, ...) and combinations of them (`any_gradient`).
