# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Sphinx extension: reference pages generated from the sources of canoP.

At each build (config-inited), writes in docs/_generated/:

- parameters.rst: the parameters of the input file read by the solver (src/), found by
  tools/canop_core.py, with its descriptions (PARAMETER_DESCRIPTIONS), the options of the physics and their
  values per model, and the parameters common to the models;
- physics_<model>.rst: for each model, its description, its parameters and, for each option of the
  [physics] section, the files of the model (their docstring and the parameters they read), found by
  tools/canop_physics.py (it runs the params(dim) functions with a stand-in for pykokkos).
"""
import ast
import json
import os
import re
import subprocess
import sys

DOCS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(DOCS)
OUT = os.path.join(DOCS, "_generated")

sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import canop_core  # noqa: E402  # pylint: disable=wrong-import-position
finally:
    sys.path.pop(0)
DESCRIPTIONS = canop_core.PARAMETER_DESCRIPTIONS

#: option of the [physics] section -> directory of a model
CATEGORIES = [
    ("initial_condition", "initial_conditions", "Initial conditions"),
    ("boundary_condition", "boundary_conditions", "Boundary conditions"),
    ("refine_condition", "refine_conditions", "Refinement criteria"),
    ("hyperbolic_flux", "hyperbolic_fluxes", "Hyperbolic fluxes"),
    ("diffusion_flux", "diffusion_fluxes", "Diffusion fluxes"),
    ("source", "sources", "Source terms"),
    ("relaxation", "relaxations", "Relaxations"),
]

#: sections of the solver shown in the reference (others are internal parameters of kalypsso-core)
CPP_SECTIONS = ("simulation", "amr", "io", "physics", "diagnostic")

#: parameters of kalypsso-core that the input file may set: (section, key, type, default)
KALYPSSO_KEYS = [
    ("amr", "cycle_frequency", "int", "1"),
    ("amr", "load_balancing_frequency", "int", "20"),
]


def _rst_table(header, rows, widths=None):
    """A list-table of reStructuredText."""
    lines = [".. list-table::", "   :header-rows: 1", "   :class: canop-params"]
    if widths:
        lines.append("   :widths: " + " ".join(str(w) for w in widths))
    lines.append("")
    for row in [header] + rows:
        for i, cell in enumerate(row):
            text = str(cell).replace("\n", " ") if cell not in (None, "") else ""
            lines.append(("   * - " if i == 0 else "     - ") + text)
    lines.append("")
    return lines


def _literal(text):
    text = str(text)
    return "``%s``" % text if text and "`" not in text else text


def _title(text, char):
    return [text, char * len(text), ""]


def _docstring(path):
    """The docstring of a Python file, or ''."""
    try:
        with open(path, encoding="utf-8") as fd:
            return ast.get_docstring(ast.parse(fd.read())) or ""
    except (OSError, SyntaxError):
        return ""


def _case(key, files):
    """The key as written in the sources (the input file is case insensitive)."""
    pattern = re.compile(r"[\"']((?i:%s))[\"']" % re.escape(key))
    for rel in files:
        try:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as fd:
                m = pattern.search(fd.read())
        except OSError:
            continue
        if m:
            return m.group(1)
    return key


def physics_scan():
    """Models and parameters of the physics (tools/canop_physics.py, in a subprocess)."""
    res = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "canop_physics.py"), ROOT],
                         capture_output=True, text=True, check=True, timeout=600)
    data = json.loads(res.stdout)
    if data.get("errors"):
        raise RuntimeError("canop_physics.py: %s" % "; ".join(map(str, data["errors"][:5])))
    return data


def cpp_scan():
    """Parameters read by the solver (tools/canop_core.py)."""
    params = canop_core.scan_cpp_parameters(ROOT)
    return {k: v for k, v in params.items()
            if k[0] in CPP_SECTIONS and any(f.startswith("src/") for f in v["files"])}


def parameters_page(cpp, physics):
    """The page of the parameters of the input file."""
    out = _title("Parameters of the input file", "=")
    out += ["This page is generated from the sources. The input file is case insensitive. The "
            "parameters of each initial condition, boundary condition, ... are listed with their "
            "file in the :doc:`physics reference <../physics-guide/reference>`.", ""]
    used = {k: v for k, v in cpp.items() if v["type"] != "ignored"}
    for section in CPP_SECTIONS:
        keys = sorted(k for k in used if k[0] == section)
        if not keys:
            continue
        out += _title("[%s]" % section, "-")
        rows = []
        for k in keys:
            v = used[k]
            desc = DESCRIPTIONS.get(k, "")
            choices = (v.get("choices") or {}).get("*")
            if choices:
                desc += " Values: %s." % ", ".join(_literal(c) for c in choices)
            rows.append([_literal(k[1]), v["type"], _literal(v["default"].strip('"')), desc])
        rows += [[_literal(key), typ, _literal(default), DESCRIPTIONS.get((sec, key), "")]
                 for sec, key, typ, default in KALYPSSO_KEYS if sec == section]
        rows.sort(key=lambda r: r[0])
        if section == "physics":
            for p in physics["parameters"]:
                if p["section"] == "physics" and p["choices"] and ("physics", p["key"]) not in used:
                    rows.append([_literal(p["key"]), p["type"], _literal(p["default"]),
                                 DESCRIPTIONS.get(("physics", p["key"])) or "File of ``physics/<model>/%s/``."
                                 % dict((c[0], c[1]) for c in CATEGORIES).get(p["key"], "")])
            rows.sort(key=lambda r: r[0])
        out += _rst_table(["Key", "Type", "Default", "Description"], rows, [18, 8, 14, 60])
        if section == "physics":
            rows = []
            for p in sorted(physics["parameters"], key=lambda p: p["key"]):
                if p["section"] == "physics" and p["choices"]:
                    for model, values in sorted(p["choices"].items()):
                        rows.append([_literal(p["key"]), model, ", ".join(_literal(v) for v in values)])
            out += _rst_table(["Option", "Model", "Values"], rows, [20, 14, 66])
    ignored = sorted(k for k, v in cpp.items() if v["type"] == "ignored")
    if ignored:
        out += _title("Accepted without effect", "-")
        out += ["These keys of the example input files are accepted and have no effect: %s." % ", ".join(
            _literal("%s.%s" % k) for k in ignored), ""]
    common = [p for p in physics["parameters"] if not p["models"] and p["section"] != "physics"]
    if common:
        out += _title("Common to the models", "-")
        out += _rst_table(["Key", "Type", "Default", "Description", "Read in"],
                          [[_literal("%s.%s" % (p["section"], _case(p["key"], p["files"]))), p["type"],
                            _literal(p["default"]), DESCRIPTIONS.get((p["section"], p["key"]), ""),
                            ", ".join(_literal(f) for f in p["files"])]
                           for p in sorted(common, key=lambda p: (p["section"], p["key"]))],
                          [22, 8, 12, 38, 20])
    return out


def model_page(model, physics):
    """The reference page of a model."""
    base = os.path.join(ROOT, "physics", model)
    out = _title(model, "=")
    doc = _docstring(os.path.join(base, "__init__.py"))
    if doc:
        out += [doc, ""]
    doc = _docstring(os.path.join(base, "model.py"))
    if doc:
        out += _title("States and equation of state (``model.py``)", "-") + [doc, ""]
    own = [p for p in physics["parameters"]
           if any(f in ("physics/%s/__init__.py" % model, "physics/%s/model.py" % model) for f in p["files"])]
    if own:
        out += _title("Parameters of the model", "-")
        out += _rst_table(["Key", "Type", "Default"],
                          [[_literal("%s.%s" % (p["section"], _case(p["key"], p["files"]))), p["type"],
                            _literal(p["default"])] for p in sorted(own, key=lambda p: (p["section"], p["key"]))],
                          [40, 10, 50])
    for option, directory, title in CATEGORIES:
        folder = os.path.join(base, directory)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.endswith(".py") and f != "__init__.py")
        if not files:
            continue
        out += _title("%s (``physics.%s``)" % (title, option), "-")
        doc = _docstring(os.path.join(folder, "__init__.py"))
        if doc:
            out += [doc, ""]
        for f in files:
            value = f[:-3]
            rel = "physics/%s/%s/%s" % (model, directory, f)
            out += _title(value, "~")
            doc = _docstring(os.path.join(folder, f))
            if doc.startswith(value + ": "):  # the title already names the option
                doc = doc[len(value) + 2:]
                doc = doc[:1].upper() + doc[1:]
            if doc:
                out += [doc, ""]
            params = [p for p in physics["parameters"] if rel in p["files"]]
            if params:
                out += _rst_table(["Key", "Type", "Default"],
                                  [[_literal("%s.%s" % (p["section"], _case(p["key"], [rel]))), p["type"],
                                    _literal(p["default"])]
                                   for p in sorted(params, key=lambda p: (p["section"], p["key"]))], [40, 10, 50])
    return out


def _write(name, lines):
    path = os.path.join(OUT, name)
    text = "..\n   Generated by docs/_ext/canop_reference.py: do not edit.\n\n" + "\n".join(lines).rstrip() + "\n"
    try:
        with open(path, encoding="utf-8") as fd:
            if fd.read() == text:
                return  # unchanged: Sphinx does not read it again
    except OSError:
        pass
    with open(path, "w", encoding="utf-8") as fd:
        fd.write(text)


def generate(app, config):  # pylint: disable=unused-argument
    """Write the generated pages."""
    os.makedirs(OUT, exist_ok=True)
    physics = physics_scan()
    _write("parameters.rst", parameters_page(cpp_scan(), physics))
    for model in physics["models"]:
        _write("physics_%s.rst" % model, model_page(model, physics))


def setup(app):
    """Register the generation of the reference pages."""
    app.connect("config-inited", generate)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
