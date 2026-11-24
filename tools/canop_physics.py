# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Parameters and options of the physics written in Python (<canoP>/physics), for canoP studio.

    python canop_physics.py <directory>

where <directory>/physics is the physics: that of the sources of canoP, or that of a campaign of
the studio (_campaigns/<campaign>/physics, its own copy);

prints a JSON object {"models": [...], "parameters": [...], "errors": [...]}; each parameter is
{"section", "key", "type", "default", "files", "models", "choices"} (choices: {model: [values]}
for the options of the input file, e.g. physics.initial_condition).

The keys of the physics are often computed (get_real(name, a + "_c", 0.5) for a in AXES): the
params(dim) functions of each model and of each file of options are run, in 2D and 3D, with the
default values; a stand-in for canop_cpp (the module embedded in canoP) records what they read.
pykokkos is replaced by an empty stand-in: no kernel is compiled, the standard library and numpy
are enough (the Python of the studio). The reads with literal section and key elsewhere in the
package (simulation.space_order, amr.epsilon_refine, the physics.* selections) are found in the
sources. Run in a subprocess: the code of the physics never runs in the studio itself.
"""

import ast
import importlib
import importlib.util
import json
import os
import sys
import types

TYPES = {"get_real": "real", "get_int": "int", "get_string": "string", "get_bool": "bool"}


class _Any:
    """Stand-in for anything of pykokkos: attributes, calls, subscripts; a decorator keeps the
    function it decorates."""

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
    pk = types.ModuleType("pykokkos")
    pk.__getattr__ = lambda name: _Any()
    core = types.ModuleType("pykokkos.core")
    setup = types.ModuleType("pykokkos.core.module_setup")
    setup.BASE_DIR = ""
    core.module_setup = setup
    pk.core = core
    sys.modules.update({"pykokkos": pk, "pykokkos.core": core, "pykokkos.core.module_setup": setup})


class Recorder:
    """The parameters read: {(section, key): entry}, with the file and the model being read."""

    def __init__(self, source):
        self.source = source
        self.params = {}
        self.file = ""
        self.model = ""

    def entry(self, section, key, typ, default, path=None, model=None):
        e = self.params.setdefault((section.lower(), key.lower()), {
            "section": section.lower(), "key": key.lower(), "type": typ, "default": default,
            "files": [], "models": [], "choices": {}})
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
        """canop_cpp: get_real(section, key, default), ... return the default value."""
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
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else repr(value)


def _literal(node):
    try:
        return _text(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError):
        return ""


def scan_literal_reads(rec, path):
    """get_real("amr", "epsilon_refine", 0.01) and select(model, [...], "initial_condition", "none", ...)
    with literal section and key in a file of the package."""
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


def load_physics(source):
    directory = os.path.join(source, "physics")
    spec = importlib.util.spec_from_file_location("physics", os.path.join(directory, "__init__.py"),
                                                  submodule_search_locations=[directory])
    package = importlib.util.module_from_spec(spec)
    sys.modules["physics"] = package
    spec.loader.exec_module(package)
    return importlib.import_module("physics.common")


def main(source):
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
                    rec.file = os.path.relpath(common.option_path(model, category, option), source)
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
    print(json.dumps({"models": models, "parameters": sorted(rec.params.values(),
                                                            key=lambda p: (p["section"], p["key"])),
                      "errors": errors}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: canop_physics.py <directory of physics/: canoP sources or a campaign>")
    main(sys.argv[1])
