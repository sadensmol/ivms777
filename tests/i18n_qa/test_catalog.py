"""AC12: every text the code marks for translation has a Russian translation, and each
translation uses the same placeholders as its English text."""

import ast
import re
import string
from collections.abc import Iterator
from pathlib import Path

import i18n
from ingest.vocab import load_vocab

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "web" / "templates"
STATIC = ROOT / "web" / "static"
SKIPPED_DIRS = {"tests", ".venv", "__pycache__", "docs", "scripts"}
CONTEXT_SEPARATOR = "\u0004"
TAG_CONTEXT = "tag"
PLURAL_FORMS = 3

_MARKED_CALL = re.compile(
    r"(?<![\w$])(?P<fn>tn|t)\(\s*(?P<q>['\"])(?P<text>(?:\\.|(?!(?P=q)).)*)(?P=q)",
    re.DOTALL,
)
_CONTEXT_ARG = re.compile(r"context\s*[=:]\s*(['\"])(.*?)\1")


def _key(text: str, context: str | None) -> str:
    return f"{context}{CONTEXT_SEPARATOR}{text}" if context else text


def _unescape(text: str) -> str:
    return re.sub(r"\\(['\"\\])", r"\1", text)


def _marked_in_markup(source: str) -> Iterator[tuple[str, bool]]:
    """(catalog key, is plural) of each `t("…")` / `tn("…", …)` call with a literal text."""
    for match in _MARKED_CALL.finditer(source):
        rest = source[match.end():]
        call_args = rest[:rest.find(")")] if ")" in rest else rest
        context = _CONTEXT_ARG.search(call_args)
        yield (_key(_unescape(match["text"]), context.group(2) if context else None),
               match["fn"] == "tn")


def _python_sources() -> Iterator[Path]:
    for path in ROOT.rglob("*.py"):
        if not SKIPPED_DIRS & set(path.relative_to(ROOT).parts):
            yield path


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _base_names(node: ast.ClassDef) -> set[str]:
    return {base.id if isinstance(base, ast.Name) else base.attr
            for base in node.bases if isinstance(base, ast.Name | ast.Attribute)}


def _marked_in_python() -> list[tuple[str, bool, str]]:
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in _python_sources()}
    classes = [node for tree in trees.values() for node in ast.walk(tree)
               if isinstance(node, ast.ClassDef)]
    messages = {"UserMessage"}
    grown = True
    while grown:
        found = {node.name for node in classes if _base_names(node) & messages}
        grown = not found <= messages
        messages |= found

    marked = []
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            position = {"translate": 1, "translate_plural": 1}.get(name)
            if name in messages:
                position = 0
            if position is None or len(node.args) <= position:
                continue
            text = node.args[position]
            if not (isinstance(text, ast.Constant) and isinstance(text.value, str)):
                continue
            context = next((kw.value.value for kw in node.keywords
                            if kw.arg == "context" and isinstance(kw.value, ast.Constant)), None)
            where = f"{path.relative_to(ROOT)}:{node.lineno}"
            marked.append((_key(text.value, context), name == "translate_plural", where))
    return marked


def _marked_in_templates_and_scripts() -> list[tuple[str, bool, str]]:
    marked = []
    scripts = [path for path in STATIC.glob("*.js") if ".min." not in path.name]
    sources = [*TEMPLATES.glob("*.html"), *scripts]
    for path in sources:
        for key, plural in _marked_in_markup(path.read_text(encoding="utf-8")):
            marked.append((key, plural, str(path.relative_to(ROOT))))
    return marked


def _fields(text: str) -> set[str]:
    return {re.split(r"[.\[]", name)[0]
            for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def _missing(marked: list[tuple[str, bool, str]]) -> list[str]:
    russian = i18n.catalog("ru")
    missing = []
    for key, plural, where in marked:
        value = russian.get(key)
        if value is None:
            missing.append(f"{where}: {key!r} has no Russian text")
        elif plural and (isinstance(value, str) or len(value) != PLURAL_FORMS):
            missing.append(f"{where}: {key!r} needs {PLURAL_FORMS} plural forms")
        elif not plural and not isinstance(value, str):
            missing.append(f"{where}: {key!r} needs one Russian text")
    return missing


def test_every_text_marked_in_templates_and_scripts_has_a_russian_text():
    marked = _marked_in_templates_and_scripts()

    assert marked, "no template or script marks a text for translation"
    assert _missing(marked) == []


def test_every_text_marked_in_python_has_a_russian_text():
    marked = _marked_in_python()

    assert marked, "no Python code marks a text for translation"
    assert _missing(marked) == []


def test_every_tag_label_has_a_russian_text():
    vocab = load_vocab(ROOT / "vocab.yaml")
    russian = i18n.catalog("ru")

    missing = [label for labels in vocab.dimensions.values() for label in labels
               if not isinstance(russian.get(_key(label, TAG_CONTEXT)), str)]

    assert missing == []


def test_every_translation_uses_the_placeholders_of_its_english_text():
    russian = i18n.catalog("ru")
    assert russian, "the Russian catalog is empty"

    wrong = []
    for key, value in russian.items():
        english = key.rpartition(CONTEXT_SEPARATOR)[2]
        try:
            expected = _fields(english)
            forms = [value] if isinstance(value, str) else list(value)
            for form in forms:
                got = _fields(form)
                if isinstance(value, str):
                    matches = got == expected
                else:
                    matches = expected - {"count"} <= got <= expected | {"count"}
                if not matches:
                    wrong.append(f"{key!r} -> {form!r}")
        except ValueError as error:
            wrong.append(f"{key!r}: malformed placeholder ({error})")

    assert wrong == []
