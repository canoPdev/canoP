# Changelog

The user-visible changes of canoP, by version (see `CONTRIBUTING.md` for the versioning rules).

## Unreleased

- New model `porousflow`: compressible flow in a porous medium of variable porosity, port of the model
  PorousFluid of canoP 2.x (branch 38-correct-diffusion-flux-discretization-SEL). All-regime flux on
  the superficial velocity with the Darcy-Forchheimer drag in the interface velocity and three low Mach
  corrections; Darcy-Forchheimer drag as a relaxation solved exactly after the time step, or as a
  source at each stage as in canoP 2.x; gravity, viscous and thermal fluxes; initial and boundary
  conditions of a porous block in a channel, Beavers-Joseph, a porous backward facing step, a porous
  plug and a porous cylinder; four examples. Its hyperbolic flux and sources match canoP 2.x to
  1e-14 on porous shock tubes; its diffusion fluxes use the compact gradients of canoP. A Riemann
  solver may take the cell size `h` (`riemann(qL, qR, uL, uR, p, h, dim, GL, GR)`), a relaxation the
  time step `dt` (`relaxation(w, qn, p, dt, dim)`: relaxation of finite rate).
- All-regime GRU scheme (Glimm Random Upwind) for a sharp material interface, ported from the branch
  implem-gru: `simulation.gru_enabled = 1`, for the model `twophase5eq` (`physics/twophase5eq/gru.py`,
  impedance factor `param.K`). First order; the volume fraction stays exactly 0 or 1; transport and
  pressure work conservative across AMR levels; well-balanced gravity with walls and AMR. Options
  `simulation.gru_coarsen`, `gru_omega0`, `gru_omega0_amr`. `settings_twophase5eq_gru_square.ini`,
  whose `gru_enabled = 1` was ignored, now runs with GRU.
- canoP studio with VS Code Remote-SSH, where code-server is not allowed: the user guide describes the
  installation, the canoP icon and Claude Code (proxy of the Claude API); `open_studio` of the MCP
  bridge recognises a Remote-SSH window and points to the canoP icon or the Ports panel of VS Code
  instead of an ssh tunnel.
- HIP backend for AMD GPUs (e.g. MI250X, MI300A): the shared Kokkos, pykokkos-base and the kernels of
  the physics are compiled with hipcc. canoP studio offers HIP in its Kokkos backends, keeps the GPU
  architecture per backend, and pre-fills the modules and Slurm constraints of Adastra (CINES) for
  OpenMP and HIP.
- canoP studio: GPUs can also be requested with `--gpus-per-node` (Slurm request `gpus-per-node`), as
  Adastra requires.
- canoP studio in VS Code Remote-SSH: the studio no longer takes the server of VS Code
  (`~/.vscode-server/.../bin/code-server`) for code-server, whose address the canoP icon opened instead
  of the port of the studio that VS Code forwards (extension 0.1.3).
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
