<!--
SPDX-FileCopyrightText: 2025 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

Regression tests
================

Each case of ``cases.py`` is a settings file of ``settings/`` modified by overrides (mesh level,
final time, options), run by canoP and compared, cell by cell, with ``references/<case>.h5``:
same number of time steps, same mesh, and for every conservative variable
``max|canoP - reference| / max|reference| <= 1e-8`` (the scale of a vector component is the
maximum of the vector). The derived variables (pressures, temperatures) are not compared: with
stiffened gases they amplify the round-off errors of the conservative variables.

Run one case (``ctest -R regression_<case>`` does the same):

    python3 regression.py run <case> --exe-2d _build/src/canoP_2d --exe-3d _build/src/canoP_3d

References
----------

The reference of a case is produced by canoP-legacy (``reference="legacy"``, uniform meshes:
canoP-legacy refines cells, canoP blocks of cells) or by canoP (``reference="canop"``: AMR, and
options where canoP differs from canoP-legacy on purpose, see below). The overrides of a case are
applied to the Lua settings file of canoP-legacy of the same name, with the names of its models
(monofluid, bifluid5eq, bifluid7eq for onephase, twophase5eq, twophase7eq). To produce the references
again (all the cases, or the given ones):

    python3 regression.py reference [<case> ...] --legacy-root ~/canoP-legacy \
        --legacy-ld-path <lib directory of the HDF5 of canoP-legacy> \
        --exe-2d _build/src/canoP_2d --exe-3d _build/src/canoP_3d --canop-version <commit>

The provenance of a reference is the ``provenance`` attribute of its file.

Differences with canoP-legacy
-----------------------------

The second order in time is a Runge-Kutta scheme of order 2 (SSP, Heun) in canoP and the
MUSCL-Hancock predictor in canoP-legacy: the cases compared with canoP-legacy run with
``time_order = 1`` (forward Euler; with ``space_order = 2`` the slopes, the fluxes, the boundary
conditions and the source terms are those of canoP-legacy), the cases with ``time_order = 2`` have a
reference produced by canoP. In the Runge-Kutta scheme the gravity is a source of each stage (second
order; canoP-legacy added it to the predictor and after the time step) and the instantaneous
relaxations of the 7 equations model are applied after the time step.

The cases compared with canoP-legacy match to 1e-12 or better. canoP corrects the following
inconsistencies of canoP-legacy (the cases that involve them have a reference produced by canoP,
and the physical tests of ``test/physics`` check the corrections):

* outflow (``neuman``) faces: the ghost face state was the cell-centred state of the ghost cell,
  neither reconstructed nor predicted, while the inside face state was: the jump at the face
  created spurious waves and transverse velocities (a problem along x did not stay uniform along
  y). The ghost face state is now the inside face state (and the ghost cell, a copy of the inside
  cell, gives zero normal gradients: no heat flux through the face);
* walls (``reflective``, ``noslip``) with diffusion fluxes: the gradients of the reversed normal
  velocity were mirrored as those of a scalar, so a wall was not a symmetry plane for the viscous
  fluxes. The gradients now come from the ghost cells, which follow the mirror symmetry of each
  variable: a half domain with a wall gives exactly the half of the symmetric full domain;
* diffusion fluxes: canoP-legacy used the limited MUSCL slopes of the two cells of a face (8 cells
  in 2D, the gradient zero at an extremum with minmod); canoP uses unlimited compact gradients at
  the face, the difference of the two cells along the normal and the mean of their centred
  differences along the other directions (6 cells in 2D, 10 in 3D), and the mean of the two cells
  as the state at the face;
* imposed pressure faces (``poiseuille`` inlet and outlet): the ghost face state was the state of
  the ghost cell, at its centre, so the imposed pressure drop was that of a length L + h (a flow
  rate too large by about h). It is now the reconstructed face state of the ghost cell, whose
  cells hold the imposed pressure at their centres: the imposed pressure at the face (second
  order);
* velocity relaxation of the 7 equations model: the internal energy of each phase changed by
  (V^2 - vk^2)/2 instead of (V - vk)^2/2, which removed sum_k mk (vk - V)^2 from the total energy;
  the kinetic energy lost now heats the phases and the total energy is conserved;
* HLL flux of the onephase model: it used the perfect gas sound speed and energy whatever the
  equation of state;
* time step: it was the stable time step of the owned cells only, so the states imposed at the
  boundaries did not limit it (the first time step of the jet, with a fluid at rest and a fast
  liquid at the inlet, was 75 times the stable one). The cells outside the domain, with the states
  of the boundary conditions, now limit the time step too (no change for the walls and the outflow
  faces, whose ghost states have the wave speeds of the inner cells);
* parameters: the default pressure of the poiseuille inlet/outlet differed from the initial
  condition, the Rayleigh-Taylor of the 7 equations model used Ly = Lz = 1, the jet of the
  5 equations model had no inlet velocity, the bubble of the underwater explosion was read from a
  section ``underwater-explosion`` and the liquid below from ``m_down`` (now ``ml_down``), and
  several settings files had keys that canoP-legacy did not read (``riemann_problem`` of
  ``settings_twophase5eq_rarefaction``, ``underwater_explosion`` of
  ``settings_twophase7eq_underwater_explosion``).

canoP also differs from canoP-legacy for:

* the asymmetric limiters ``smart``, ``osher`` and ``charm``: canoP-legacy limits the slope of a
  cell with the differences of its two faces in the order p4est visits them, canoP always uses
  (left, right) (the symmetric limiters give the same slopes);
* the ``dirichlet`` boundary condition at second order (or with diffusion fluxes): the ghost cell
  of canoP-legacy has no conservative state and its slopes are NaN, canoP uses the imposed state;
* the bulk viscosity of the gas of the 5 equations model: canoP-legacy reads it from
  ``param.eosFluid.eta``, canoP from ``param.eos_g.eta``.

The limiters ``maxmod`` and ``charm``, outside the TVD region, give NaN on the blast test case
after a few steps (with canoP-legacy too).
