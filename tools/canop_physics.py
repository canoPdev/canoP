# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""List the parameters and options of the Python physics of canoP, for canoP studio.

    python canop_physics.py <directory>

<directory>/physics is the physics to scan: that of the canoP sources, or the copy of a studio
campaign (_campaigns/<campaign>/physics).

Prints a JSON object {"models": [...], "parameters": [...], "errors": [...]}. Each parameter is
{"section", "key", "type", "default", "files", "models", "choices", "descriptions", "choice_docs"};
"choices" maps each model to the valid values of an option of the input file (e.g.
physics.initial_condition), "choice_docs" each model to {value: summary of its file}, and
"descriptions" each model (or "*" for the files outside the models) to the description of the key.

A description comes from the list of the parameters in the docstring of a file reading the key: an
item ``- ``key1``, ``key2`` (3D): description;`` describes its keys, given with or without their
section (``param.gravity_x``); ``<f>`` stands for any name part (``face<f>.m``), ``*`` for any end
(``eos_l.*``).

Parameter keys are often computed (get_real(name, a + "_c", 0.5) for a in AXES), so the params(dim)
functions of each model and of each option file are run, in 2D and 3D, with the default values,
against a stand-in for canop_cpp (the module embedded in canoP) that records what they read.
pykokkos is replaced by an empty stand-in: no kernel is compiled, and the standard library and numpy
(the Python of the studio) are enough. Reads with a literal section and key elsewhere in the package
(simulation.space_order, amr.epsilon_refine, the physics.* selections) are found by parsing the
sources. The studio runs this script in a subprocess, so the physics code never runs in the studio.
"""

import ast
import importlib
import importlib.util
import json
import os
import re
import sys
import types

TYPES = {"get_real": "real", "get_int": "int", "get_string": "string", "get_bool": "bool"}
#: key of the input file (section physics) of each category of options
OPTION_KEYS = {"initial_conditions": "initial_condition", "boundary_conditions": "boundary_condition",
               "refine_conditions": "refine_condition", "hyperbolic_fluxes": "hyperbolic_flux",
               "diffusion_fluxes": "diffusion_flux", "sources": "source", "relaxations": "relaxation"}


class _Any:
    """Stand-in for any pykokkos object: attributes, calls and subscripts return a stand-in.

    Called with a single callable, as a decorator, it returns that callable unchanged.
    """

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]):
            return args[0]
        return _Any()

    def __getitem__(self, key):
        return _Any()

    def __iter__(self):
        return iter(())


def _stub_pykokkos():
    """Install an empty pykokkos module, with pykokkos.core.module_setup, in sys.modules."""
    pk = types.ModuleType("pykokkos")
    pk.__getattr__ = lambda name: _Any()
    core = types.ModuleType("pykokkos.core")
    setup = types.ModuleType("pykokkos.core.module_setup")
    setup.BASE_DIR = ""
    core.module_setup = setup
    pk.core = core
    sys.modules.update({"pykokkos": pk, "pykokkos.core": core, "pykokkos.core.module_setup": setup})


class Recorder:
    """Parameters read by the physics, {(section, key): entry}, and the file and model being run."""

    def __init__(self, source):
        self.source = source
        self.params = {}
        self.file = ""
        self.model = ""

    def entry(self, section, key, typ, default, path=None, model=None):
        """Return the entry of section.key, created if needed, after recording the file and model reading it."""
        e = self.params.setdefault((section.lower(), key.lower()), {
            "section": section.lower(), "key": key.lower(), "type": typ, "default": default,
            "files": [], "models": [], "choices": {}, "descriptions": {}, "choice_docs": {}})
        if not e["default"] and default not in (None, ""):
            e["default"] = default
        path = path if path is not None else self.file
        if path and path not in e["files"]:
            e["files"].append(path)
        model = model if model is not None else self.model
        if model and model not in e["models"]:
            e["models"].append(model)
        return e

    def module(self):
        """Return a stand-in canop_cpp whose getters (get_real, ...) record each read and return its default."""
        mod = types.ModuleType("canop_cpp")

        def getter(name):
            def get(section, key, default):
                self.entry(section, key, TYPES[name], _text(default))
                return default
            return get

        for name in TYPES:
            setattr(mod, name, getter(name))
        return mod


def _text(value):
    """Format a value as written in an ini file."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else repr(value)


def _literal(node):
    try:
        return _text(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError):
        return ""


def scan_literal_reads(rec, path):
    """Record the reads with a literal section and key in the file `path` of the package.

    These are calls such as get_real("amr", "epsilon_refine", 0.01) and
    select(model, [...], "initial_condition", "none", ...).
    """
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)
    except (OSError, SyntaxError):
        return
    rel = os.path.relpath(path, rec.source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name, args = node.func.id, node.args
        if name in TYPES and len(args) >= 2 and all(isinstance(a, ast.Constant) and isinstance(a.value, str)
                                                     for a in args[:2]):
            rec.entry(args[0].value, args[1].value, TYPES[name], _literal(args[2]) if len(args) > 2 else "",
                      path=rel, model="")
        elif name == "select" and len(args) >= 4 and isinstance(args[2], ast.Constant) and \
                isinstance(args[2].value, str):
            rec.entry("physics", args[2].value, "string", _literal(args[3]), path=rel, model="")


def _docstring(path):
    """The docstring of a Python file, or ''."""
    try:
        with open(path, encoding="utf-8") as f:
            return ast.get_docstring(ast.parse(f.read(), path)) or ""
    except (OSError, SyntaxError, ValueError):
        return ""


def _plain(text):
    """Text of a docstring without its reStructuredText marks, on one line."""
    return " ".join(text.replace("``", "").split())


def summary(path):
    """First paragraph of the docstring of an option or model file, without its leading '[Model ]<name>: '."""
    first = _docstring(path).split("\n\n")[0]
    return _plain(re.sub(r"^(Model\s+)?\w+:\s*", "", first))


def docstring_items(path):
    """Items of the parameter lists of the docstring of a file: [(keys, description)].

    An item starts with keys between double backquotes and a colon:
    ``- ``x_c``, ``y_c``, ``z_c`` (3D): centre of the sphere;``. Its following lines are indented.
    """
    items, current = [], None
    for line in _docstring(path).splitlines():
        if line.startswith("- "):
            current = [line[2:]]
            items.append(current)
        elif current is not None and line.startswith("  ") and line.strip():
            current.append(line.strip())
        else:
            current = None
    out = []
    for lines in items:
        text = " ".join(lines)
        m = re.match(r"((?:``[^`]+``|[^:`])*?):\s+(.*)$", text)
        if not m or not m.group(1).startswith("``"):
            continue
        keys = [k.lower() for k in re.findall(r"``([^`]+)``", m.group(1))
                if re.sub(r"<[^>]*>|\*", "", k).strip(" ._")]  # not a placeholder alone (``<s>``)
        out.append((keys, _plain(m.group(2)).rstrip(";.") + "."))
    return out


def describe(items, section, key):
    """Description of section.key in docstring_items, or ''.

    A key given in full comes before a pattern (``face<f>.m``, ``eos_l.*``).
    """
    names = (key, section + "." + key)
    for keys, text in items:
        if any(k in names for k in keys):
            return text
    for keys, text in items:
        for k in keys:
            if "<" in k or "*" in k:
                parts = re.split(r"(<[^>]*>|\*)", k)
                pattern = "".join("[a-z0-9_]+" if p.startswith("<") else ".+" if p == "*" else re.escape(p)
                                  for p in parts)
                if any(re.fullmatch(pattern, n) for n in names):
                    return text
    return ""


def add_descriptions(rec):
    """Set the descriptions of the keys read by the files of the physics, per model ("*" outside)."""
    cache = {}
    for e in rec.params.values():
        for rel in e["files"]:
            parts = rel.split(os.sep)
            model = parts[1] if len(parts) > 2 and parts[0] == "physics" else "*"
            if model in e["descriptions"]:
                continue
            if rel not in cache:
                cache[rel] = docstring_items(os.path.join(rec.source, rel))
            text = describe(cache[rel], e["section"], e["key"])
            if text:
                e["descriptions"][model] = text


def load_physics(source):
    """Import <source>/physics as the package `physics` and return its module `physics.common`."""
    directory = os.path.join(source, "physics")
    spec = importlib.util.spec_from_file_location("physics", os.path.join(directory, "__init__.py"),
                                                  submodule_search_locations=[directory])
    package = importlib.util.module_from_spec(spec)
    sys.modules["physics"] = package
    spec.loader.exec_module(package)
    return importlib.import_module("physics.common")


def main(source):
    """Run the physics found in <source>/physics and print its models, parameters and errors as JSON."""
    source = os.path.abspath(source)
    rec = Recorder(source)
    errors = []
    _stub_pykokkos()
    sys.modules["canop_cpp"] = rec.module()
    common = load_physics(source)
    models = common.models()

    for name in sorted(os.listdir(os.path.join(source, "physics"))):
        if name.endswith(".py"):
            scan_literal_reads(rec, os.path.join(source, "physics", name))

    for model in models:
        rec.model = model
        try:
            package = importlib.import_module("physics." + model)
        except Exception as err:  # noqa: BLE001 (any error of the model is reported, not fatal)
            errors.append("physics/%s/__init__.py: %s" % (model, err))
            continue
        for dim in (2, 3):
            rec.file = os.path.relpath(package.__file__, source)
            try:
                package.params(dim)
            except Exception as err:  # noqa: BLE001
                errors.append("%s params(%d): %s" % (rec.file, dim, err))
            for category in common.CATEGORIES:
                for option in common.options(model, category):
                    path = common.option_path(model, category, option)
                    rec.file = os.path.relpath(path, source)
                    if dim == 2 and category in OPTION_KEYS:
                        docs = rec.entry("physics", OPTION_KEYS[category], "string", "", path="",
                                         model="")["choice_docs"].setdefault(model, {})
                        docs[option] = summary(path)
                    try:
                        host = common.option_host(model, category, option)
                        if "params" in host:
                            host["params"](dim)
                    except Exception as err:  # noqa: BLE001
                        errors.append("%s params(%d): %s" % (rec.file, dim, err))
            rec.file = ""
            try:
                listed = common.list_options(model, dim)
            except Exception as err:  # noqa: BLE001
                errors.append("list_options(%s, %d): %s" % (model, dim, err))
                listed = []
            for keys, values in listed:
                values = [v.strip() for v in values.split(",") if v.strip()]
                for full in keys.split(","):
                    section, _, key = full.strip().partition(".")
                    e = rec.entry(section, key, "string", "none" if values[:1] == ["none"] else "", path="")
                    have = e["choices"].setdefault(model, [])
                    have += [v for v in values if v not in have]
        rec.model = ""

    e = rec.entry("simulation", "model", "string", "", path="", model="")
    e["choices"] = {m: [m] for m in models}
    e["choice_docs"] = {m: {m: summary(os.path.join(source, "physics", m, "__init__.py"))} for m in models}
    add_descriptions(rec)
    print(json.dumps({"models": models, "parameters": sorted(rec.params.values(),
                                                            key=lambda p: (p["section"], p["key"])),
                      "errors": errors}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: canop_physics.py <directory of physics/: canoP sources or a campaign>")
    main(sys.argv[1])
