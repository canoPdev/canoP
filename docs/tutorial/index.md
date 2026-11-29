<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Tutorial: canoP studio

This tutorial runs canoP from canoP studio, from the build to a convergence study:

1. {doc}`build`: the settings of the build and of the runs, and a first build of canoP;
2. {doc}`run`: a run outside campaigns, from its initial condition to its results;
3. {doc}`campaign`: a new initial condition written in Python and a campaign that measures the order
   of convergence of the scheme.

It assumes that canoP studio is installed and open (see {doc}`../getting-started/installation`):
on a cluster, in VS Code in the browser (code-server) on a login node, the canoP icon of the left
bar starts the studio. Its interface is in English or in French: the FR/EN switch of the top bar.

The screenshots come from a cluster with Slurm; paths and environment modules are shown with neutral
values (`~/canoP`, `module load gcc cmake ...`). They are taken by `docs/tutorial/screenshots.py`
from a running studio, to be redone when the interface changes.

```{toctree}
:maxdepth: 1

build
run
campaign
```
