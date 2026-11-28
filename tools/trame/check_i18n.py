# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Check the translations of canoP studio (tools/canop_i18n.py).

Every text wrapped in tr() or tr_js() in the studio must have an English translation in
tools/canop_i18n_en.py, with the same placeholders (%s, %(name)s, ...) and, inside {{ ... }}, the
same expression (same names, same number of quotes). A tr() of an f-string cannot be translated and
is an error. Unused translations are reported, not errors.

    python3 tools/trame/check_i18n.py [--extra fragment.json ...] [files...]

--extra adds translations from JSON files ({"French": "English"}), checked as if they were in the
catalog. Exit status 1 when an error is found.
"""
import argparse
import ast
import glob
import json
import os
import re
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)

PRINTF = re.compile(r"%(?:\(\w+\))?[-#0 +]*(?:\d+|\*)?(?:\.\d+)?[sdifgeExXrc%]")
MUSTACHE = re.compile(r"\{\{(.*?)\}\}", re.S)
JS_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`(?:[^`\\]|\\.)*`")
JS_NAME = re.compile(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*")


def default_files():
    """The Python files of the studio that may hold texts to translate."""
    files = [os.path.join(TOOLS, "canop_core.py")]
    files += sorted(glob.glob(os.path.join(TOOLS, "trame", "canop_*.py")))
    files.append(os.path.join(TOOLS, "trame", "campaign_template", "analysis.py"))
    files += sorted(glob.glob(os.path.join(TOOLS, "trame", "run_view", "*.py")))
    return files


def calls(path):
    """[(line, kind, text or None)] of the tr()/tr_js() calls of a file; text None: not a constant."""
    with open(path, encoding="utf-8") as fd:
        tree = ast.parse(fd.read(), path)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if name not in ("tr", "tr_js"):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            found.append((node.lineno, "text", arg.value))
        elif isinstance(arg, ast.JoinedStr):
            found.append((node.lineno, "fstring", None))
        else:
            found.append((node.lineno, "dynamic", None))
    return found


def expression_shape(text):
    """Names and quote counts of the {{ ... }} expressions of a text, translation-independent."""
    shapes = []
    for expr in MUSTACHE.findall(text):
        quotes = (expr.count("'"), expr.count('"'))
        names = sorted(JS_NAME.findall(JS_STRING.sub("", expr)))
        shapes.append((names, quotes))
    return shapes


def check_pair(fr, en):
    """Problems of a translation, as a list of strings."""
    problems = []
    if sorted(PRINTF.findall(fr)) != sorted(PRINTF.findall(en)):
        problems.append("placeholders %s != %s" % (sorted(PRINTF.findall(fr)), sorted(PRINTF.findall(en))))
    if expression_shape(fr) != expression_shape(en):
        problems.append("{{ }} expressions differ")
    if not en.strip() and fr.strip():
        problems.append("empty translation")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extra", action="append", default=[], help="JSON file of more translations")
    parser.add_argument("files", nargs="*", help="files to check (default: the studio)")
    args = parser.parse_args()

    from canop_i18n_en import EN  # pylint: disable=import-outside-toplevel
    catalog = dict(EN)
    for extra in args.extra:
        with open(extra, encoding="utf-8") as fd:
            catalog.update(json.load(fd))

    errors, used, dynamic = [], set(), 0
    for path in args.files or default_files():
        rel = os.path.relpath(path, os.path.dirname(TOOLS))
        for line, kind, text in calls(path):
            if kind == "fstring":
                errors.append("%s:%d: tr() of an f-string cannot be translated" % (rel, line))
            elif kind == "dynamic":
                dynamic += 1
            elif text not in catalog:
                errors.append("%s:%d: no translation for %r" % (rel, line, text))
            else:
                used.add(text)
                errors += ["%s:%d: %s: %r" % (rel, line, p, text) for p in check_pair(text, catalog[text])]
    for text in sorted(set(catalog) - used):
        if not args.files:
            print("unused translation: %r" % text)
    for e in errors:
        print(e)
    print("check_i18n: %d texts, %d translations, %d tr() of a variable, %d errors"
          % (len(used), len(catalog), dynamic, len(errors)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
