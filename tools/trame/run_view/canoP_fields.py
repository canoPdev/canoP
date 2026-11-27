# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Derived fields of THIS RUN, shown in the view of canoP studio beside the fields of the outputs.

Each run directory has its own copy (canoP_fields.py, next to canoP_view.py),
made from tools/trame/run_view/ the first time the run is shown: changing it
changes this run only. The studio reloads it as soon as it is saved.

derived_fields(f) receives the cell fields of the outputs as a dict
{name: numpy array (one value per cell)} and returns a dict of new fields,
{name: numpy array of the same length}. NaN and inf are shown as 0.
"""

import numpy as np  # noqa: F401 (for the fields added to the run's copy)  # pylint: disable=unused-import


def derived_fields(f):
    """Return the derived fields of this run, {name: array}.

    Example (the names are those of io.write_variables, the variables of
    physics/<model>/__init__.py: m, mE, mV_x, P, T, V_x, ...):

        m = f.get("m")
        if m is not None and "mV_x" in f:
            out["V_x"] = f["mV_x"] / m
    """
    out = {}
    return out
