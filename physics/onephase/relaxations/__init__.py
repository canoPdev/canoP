# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Relaxations: one file per value of ``physics.relaxation`` (or ``none``).

A relaxation file defines:

- ``relaxation(w, qn, p, dt, dim)``: replaces the conservative state ``w`` of a cell by its state
  after a relaxation during the time step ``dt`` (its projection on the equilibrium for an
  instantaneous relaxation), ``qn`` being the primitive state of ``w``. It applies once per time
  step, after the time integration (after the average of the stages at ``time_order = 2``).
"""
