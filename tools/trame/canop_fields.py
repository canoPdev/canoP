# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Derived fields of the view: those of the run shown, defined in its own
<run dir>/canoP_fields.py (copied from tools/trame/run_view/canoP_fields.py
the first time the run is shown). See canop_view.
"""

import canop_view


def derived_fields(f):
    return canop_view.derived_fields(f)
