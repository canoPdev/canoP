# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Relaxations: one file per value of ``physics.relaxation`` (or ``none``).

A relaxation file defines one of:

- ``relaxation(w, qn, p, dim)``: replaces the conservative state ``w`` of a cell by its projection
  on the equilibrium (instantaneous relaxation), ``qn`` being the primitive state of ``w``;
- ``relaxation(w, qn, p, dt, dim)``: integrates over the time step ``dt`` a relaxation of finite
  rate (a stiff source of the cell, solved exactly).

It applies once per time step, after the time integration: a relaxation of finite rate is split
from the other terms, at first order in time where it acts (the other terms keep the order of
``simulation.time_order``).

The model has ``darcy``, the Darcy-Forchheimer drag (``darcy.py``).
"""
