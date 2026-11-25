<!--
SPDX-FileCopyrightText: 2026 canoP authors

SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# Documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org): pages in Markdown
([MyST](https://myst-parser.readthedocs.io)), the [Furo](https://pradyunsg.me/furo/) theme, and the C++
API from [Doxygen](https://www.doxygen.nl) through [Breathe](https://breathe.readthedocs.io). Read the
Docs builds it from `.readthedocs.yaml`.

```bash
pip install -r docs/requirements.txt     # and doxygen, for the C++ API
sphinx-build -b html docs docs/_build/html
```

Generated at each build:

- the {doc}`../_generated/parameters` (`tools/canop_core.py` scans the C++ sources) and the
  {doc}`../physics-guide/reference` (`tools/canop_physics.py` runs the `params` functions of the
  physics): `docs/_ext/canop_reference.py`, written into `docs/_generated/`;
- the XML of Doxygen (`docs/Doxyfile`, into `docs/_build/doxygen/`).

The descriptions of the reference pages are the docstrings of the files of `physics/`, and those of the
C++ API the Doxygen comments of `src/`: keep them short and up to date with the code.
