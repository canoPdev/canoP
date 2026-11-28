# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Language of the texts of canoP studio: French or English.

The texts are written in French in the code, wrapped in tr(); their English translations are in
canop_i18n_en.py (EN, French text -> English text). tr() returns the text in the current language,
chosen in the studio (setting `language`), so a text must be translated when it is shown, not when
a module is imported: module-level constants and state values set once are recomputed when the
language changes (refresh_language() of the modules of the studio).

A translation keeps the placeholders of the text (%s, %d, %(name)s, {{ ... }}), and, for a text that
is part of a JavaScript expression, its quotes: tools/trame/check_i18n.py checks both, and that every
text wrapped in tr() has a translation.
"""
import json

from canop_i18n_en import EN

LANGUAGES = ("en", "fr")
DEFAULT_LANGUAGE = "en"  # new installations; settings saved before the choice existed are in French

_current = {"language": DEFAULT_LANGUAGE}


def set_language(language):
    """Choose the language of the texts ('en' or 'fr'; anything else: the default)."""
    _current["language"] = language if language in LANGUAGES else DEFAULT_LANGUAGE


def language():
    """Current language of the texts."""
    return _current["language"]


def tr(text):
    """`text` (French, as written in the code) in the current language."""
    if _current["language"] == "en":
        return EN.get(text, text)
    return text


def tr_js(text):
    """tr(text) as a single-quoted JavaScript string literal, for a text inside an expression of the page.

    Safe inside {{ }} and in a bound attribute (label=("... + %s" % tr_js(...),)), which trame writes
    as :label="<expression>" without escaping: no double quote, no & nor < > in the literal.
    """
    escaped = json.dumps(tr(text), ensure_ascii=False)[1:-1].replace('\\"', '"')  # JSON escapes, unquoted
    for char, code in (("'", "\\u0027"), ('"', "\\u0022"), ("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e")):
        escaped = escaped.replace(char, code)
    return "'" + escaped + "'"
