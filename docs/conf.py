# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Sphinx configuration of the canoP documentation.

The reference pages of the parameters and of the physics are generated at each build from the
sources (_ext/canop_reference.py). The C++ API comes from Doxygen (XML) through Breathe: Doxygen
runs at the start of the build when it is installed.
"""
import os
import re
import shutil
import subprocess
import sys

from sphinx.util import logging

DOCS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(DOCS, "_ext"))

project = "canoP"
author = "canoP authors"
copyright = "2026, canoP authors"  # pylint: disable=redefined-builtin
# the version of canoP, set in CMakeLists.txt (CANOP_VERSION)
with open(os.path.join(DOCS, "..", "CMakeLists.txt"), encoding="utf-8") as fd_cmake:
    release = re.search(r'set\(CANOP_VERSION "([^"]+)"\)', fd_cmake.read()).group(1)
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "breathe",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "canop_reference",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md"]
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist", "fieldlist"]
myst_heading_anchors = 3

# -- HTML --------------------------------------------------------------------------------------
html_theme = "furo"
html_title = "canoP"
html_static_path = ["_static"]
html_css_files = ["canop.css"]
html_favicon = "_static/canoP-icon.png"
html_theme_options = {
    "light_logo": "canoP-logo.png",
    "dark_logo": "canoP-logo-dark.png",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/canoPdev/canoP/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#085264", "color-brand-content": "#085264"},
    "dark_css_variables": {"color-brand-primary": "#4fb3c9", "color-brand-content": "#4fb3c9"},
}

# -- C++ API (Doxygen XML through Breathe) -----------------------------------------------------
DOXYGEN_XML = os.path.join(DOCS, "_build", "doxygen", "xml")
breathe_projects = {"canoP": DOXYGEN_XML}
breathe_default_project = "canoP"
breathe_default_members = ("members",)
cpp_index_common_prefix = ["canop::"]
# Each doxygenfile of the C++ API page declares the namespace canop again: Sphinx reports it as a
# duplicate C++ declaration, an error on Read the Docs (warnings are errors there).
suppress_warnings = ["duplicate_declaration.cpp"]


def run_doxygen(app):
    """Run Doxygen (Doxyfile) to produce the XML read by Breathe."""
    if shutil.which("doxygen") is None:
        logging.getLogger(__name__).warning("doxygen not found: the C++ API pages are empty")
        os.makedirs(DOXYGEN_XML, exist_ok=True)
        index = os.path.join(DOXYGEN_XML, "index.xml")
        if not os.path.exists(index):
            with open(index, "w", encoding="utf-8") as fd:
                fd.write('<?xml version="1.0"?>\n<doxygenindex version="1.9.8"></doxygenindex>\n')
        return
    os.makedirs(os.path.dirname(DOXYGEN_XML), exist_ok=True)
    subprocess.run(["doxygen", "Doxyfile"], cwd=DOCS, check=True)


def setup(app):
    """Run Doxygen before reading the pages."""
    app.connect("builder-inited", run_doxygen)
