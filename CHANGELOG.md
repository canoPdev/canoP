# Changelog

The user-visible changes of canoP, by version (see `CONTRIBUTING.md` for the versioning rules).

## Unreleased

- Model `particleflow`: a disperse phase of particles (spray) by a quadrature method of moments with
  two velocity nodes, dragged by a carrier flow, ported from canoP legacy; kinetic flux, exact drag
  and gravity after each time step, examples `settings/settings_particleflow_*.ini`.
- The relaxations of the physics (`physics.relaxation`) receive the time step:
  `relaxation(w, qn, p, dt, dim)`.
- canoP studio in English or in French: a FR/EN switch in the top bar, saved in the settings. New
  installations start in English; studios set up before keep French.
- Tutorial of canoP studio in the documentation: the build, a run of the blast example, and a
  convergence campaign with a new initial condition in Python and its analysis.
- canoP studio: `analyse()` of the `analysis.py` of a campaign receives the full id of each run (its
  directory is `workspace/<id>/`), no longer its first 8 characters.
- canoP studio: the `# [canoP studio]` version lines at the top of the input file of a run are in
  English, whatever the language of the studio.
- canoP studio: the example of the parameters to vary in New campaign uses the current keys
  (`simulation.cfl`, `amr.max_refine`).
- canoP studio: the git repository of a new campaign has its `README.md` in English, and the commits
  the studio makes there (creation, physics, launch) have English messages.
- canoP studio: a run prepared again (e.g. in a campaign cloned from its git repository) or
  relaunched from the Run tab no longer keeps the metrics of its previous launch; those of the new
  launch are computed when it finishes.

## 0.1.0 - 2026-11-27

First release of canoP with its physics written in Python. The numbering restarts at 0.1.0.

- Physics in Python with pykokkos: one directory per model in `physics/`, one file per option
  (initial condition, boundary condition, flux, ...) chosen in the `[physics]` section of the input
  file; kernels compiled for the CPU or the GPU at the first run.
- Models `onephase`, `twophase5eq` and `twophase7eq`.
- HLL, HLLC and all-regime fluxes, MUSCL reconstruction, forward Euler or SSP Runge-Kutta 2,
  viscous and thermal fluxes with compact gradients, gravity, block-based AMR, MPI.
- Kokkos backends OpenMP and CUDA.
- Self-contained build: canoP builds Kokkos, pykokkos-base and pykokkos, and sets up its Python
  environment in `.local/`. Linux and macOS.
- canoP studio: input files, builds, runs (local or Slurm), parameter studies with versioned
  physics, views of the results, MCP tools for AI agents.
- Documentation on Read the Docs, CI on GitHub Actions.
