# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Derived fields of the view, defined by the run shown in its own <run dir>/canoP_fields.py.

That file is copied from tools/trame/run_view/canoP_fields.py the first time the run is shown.
See canop_view.
"""

import canop_view


def derived_fields(f):
    """Derived fields of the run shown, from its cell fields `f`."""
    return canop_view.derived_fields(f)
