<!--
SPDX-FileCopyrightText: 2025 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

Regression tests
================

Each case of ``cases.py`` is a settings file of ``settings/`` modified by overrides (mesh level,
final time, options), run by canoP and compared, cell by cell, with ``references/<case>.h5``:
same number of time steps, same mesh, and for every conservative variable
``max|canoP - reference| / max|reference| <= 1e-8`` (the scale of a component of a vector or of a
symmetric tensor is the maximum of all its components). The derived variables (pressures,
temperatures) are not compared: with stiffened gases they amplify the round-off errors of the
conservative variables.

Run one case (``ctest -R regression_<case>`` does the same):

    python3 regression.py run <case> --exe-2d _build/src/canoP_2d --exe-3d _build/src/canoP_3d

References
----------

A reference is produced either by canoP 2.x, the previous C++ implementation of the physics
(``reference="legacy"``), or by canoP itself (``reference="canop"``). The provenance of a reference
is the ``provenance`` attribute of its file.

- ``legacy`` references: uniform meshes and ``time_order = 1`` (canoP 2.x uses a MUSCL-Hancock
  predictor at second order in time, canoP an SSP Runge-Kutta 2); they match to 1e-12 or better. The
  overrides of a case are applied to the Lua settings file of canoP 2.x of the same name (models
  monofluid, bifluid5eq, bifluid7eq).
- ``canop`` references: AMR, ``time_order = 2``, and the treatments below, which the physical tests
  of ``test/physics`` check.

To produce the references again (all the cases, or the given ones):

    python3 regression.py reference [<case> ...] --legacy-root <canoP 2.x sources> \
        --legacy-ld-path <lib directory of its HDF5> \
        --exe-2d _build/src/canoP_2d --exe-3d _build/src/canoP_3d --canop-version <commit>

Treatments checked by canoP references
--------------------------------------

* outflow (``neuman``) faces: the ghost face state is the inside face state, and the ghost cell, a
  copy of the inside cell, gives zero normal gradients (no heat flux through the face);
* walls (``reflective``, ``noslip``) with diffusion fluxes: the gradients come from the ghost cells,
  which follow the mirror symmetry of each variable, so a half domain with a wall gives exactly the
  half of the symmetric full domain;
* diffusion fluxes: unlimited compact gradients at the face (the difference of the two cells along
  the normal and the mean of their centred differences along the other directions: 6 cells in 2D,
  10 in 3D), and the mean of the two cells as the state at the face;
* imposed pressure faces (``poiseuille`` inlet and outlet): the face state is the reconstructed state
  of the ghost cells, which hold the imposed pressure at their centres, so the pressure is imposed at
  the face (second order);
* velocity relaxation of the 7 equations model: the kinetic energy lost by the phases heats them and
  the total energy is conserved;
* HLL flux of the onephase model: sound speed and energy of the equation of state of the model;
* time step: the cells outside the domain, with the states of the boundary conditions, limit it too;
* the asymmetric limiters ``smart``, ``osher`` and ``charm``: the slope of a cell uses its (left,
  right) differences;
* the ``dirichlet`` boundary condition at second order or with diffusion fluxes: the ghost cells hold
  the imposed state;
* the bulk viscosity of the gas of the 5 equations model: ``param.eos_g.eta``;
* the model ``particleflow``, all its cases: its counterpart in canoP legacy (``particlefluid``,
  branch ``48-temporary-spray-model-implementation-as-an-independent-model``) limits the moments
  (maximum principle) and applies the drag in each stage of the time integration, which canoP does
  not do (see ``physics/particleflow/__init__.py``). Its cases cover its initial, boundary and
  refinement conditions, its relaxations, the option ``param.energy_preserving``, the first order,
  AMR and 3D; ``test/physics`` checks its mirror symmetry with walls, its outflow faces and its
  exact drag.

The limiters ``maxmod`` and ``charm``, outside the TVD region, give NaN on the blast test case after
a few steps.
