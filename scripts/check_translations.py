"""Every text the code marks for translation has its Russian text (design §13.2).

Marks are `t("…")` / `tn("…", …)` in the page templates and scripts, and literal texts
given to `translate`, `translate_plural` and `UserMessage` (or a class derived from it) in
Python. The catalog is `i18n/ru.json` merged with `i18n/ru.scripts.json`.
"""

import ast
import json
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.lint_report import parse_root, report

CONTEXT_SEPARATOR = "\u0004"
PLURAL_FORMS = 3
_CATALOGS = ("i18n/ru.json", "i18n/ru.scripts.json")
_SKIPPED_PARTS = frozenset({"tests", ".venv", "__pycache__", "docs", "scripts"})
_TEXT_POSITION = {"translate": 1, "translate_plural": 1}
_MARKED_CALL = re.compile(
    r"(?<![\w$])(?P<fn>tn|t)\(\s*(?P<q>['\"])(?P<text>(?:\\.|(?!(?P=q)).)*)(?P=q)",
    re.DOTALL,
)
_CONTEXT_ARG = re.compile(r"context\s*[=:]\s*(['\"])(.*?)\1")


@dataclass(frozen=True, slots=True, kw_only=True)
class Mark:
    text: str
    context: str | None
    plural: bool
    where: str

    @property
    def key(self) -> str:
        return f"{self.context}{CONTEXT_SEPARATOR}{self.text}" if self.context else self.text

    @property
    def label(self) -> str:
        return repr(self.text) if self.context is None else f"{self.text!r} (context {self.context!r})"


def _catalog(root: Path) -> dict[str, object]:
    catalog: dict[str, object] = {}
    for rel in _CATALOGS:
        path = root / rel
        if path.is_file():
            catalog |= json.loads(path.read_text(encoding="utf-8"))
    return catalog


def _marks_in_markup(root: Path) -> Iterator[Mark]:
    scripts = [p for p in sorted((root / "web/static").glob("*.js")) if ".min." not in p.name]
    for path in [*sorted((root / "web/templates").glob("*.html")), *scripts]:
        source = path.read_text(encoding="utf-8")
        for match in _MARKED_CALL.finditer(source):
            rest = source[match.end() :]
            context = _CONTEXT_ARG.search(rest[: rest.find(")")] if ")" in rest else rest)
            yield Mark(
                text=re.sub(r"\\(['\"\\])", r"\1", match["text"]),
                context=context.group(2) if context else None,
                plural=match["fn"] == "tn",
                where=f"{path.relative_to(root).as_posix()}:{source.count(chr(10), 0, match.start()) + 1}",
            )


def _python_trees(root: Path) -> dict[Path, ast.Module]:
    return {
        path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for path in sorted(root.rglob("*.py"))
        if not _SKIPPED_PARTS & set(path.relative_to(root).parts)
    }


def _base_names(node: ast.ClassDef) -> set[str]:
    return {
        base.id if isinstance(base, ast.Name) else base.attr
        for base in node.bases
        if isinstance(base, ast.Name | ast.Attribute)
    }


def _message_classes(trees: Mapping[Path, ast.Module]) -> set[str]:
    classes = [n for tree in trees.values() for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    messages = {"UserMessage"}
    while True:
        found = {node.name for node in classes if _base_names(node) & messages}
        if found <= messages:
            return messages
        messages |= found


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _marks_in_python(root: Path, trees: Mapping[Path, ast.Module]) -> Iterator[Mark]:
    messages = _message_classes(trees)
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            position = 0 if name in messages else _TEXT_POSITION.get(name or "")
            if position is None or len(node.args) <= position:
                continue
            text = node.args[position]
            if not (isinstance(text, ast.Constant) and isinstance(text.value, str)):
                continue
            context = next(
                (
                    kw.value.value
                    for kw in node.keywords
                    if kw.arg == "context"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ),
                None,
            )
            yield Mark(
                text=text.value,
                context=context,
                plural=name == "translate_plural",
                where=f"{path.relative_to(root).as_posix()}:{node.lineno}",
            )


def _violation(mark: Mark, value: object) -> str | None:
    if value is None:
        return f"{mark.where}: {mark.label} has no Russian text"
    if mark.plural and not (isinstance(value, list) and len(value) == PLURAL_FORMS):
        return f"{mark.where}: plural {mark.label} needs {PLURAL_FORMS} Russian forms"
    if not mark.plural and not isinstance(value, str):
        return f"{mark.where}: {mark.label} needs one Russian text, not plural forms"
    return None


def _violations(root: Path) -> list[str]:
    catalog = _catalog(root)
    try:
        trees = _python_trees(root)
    except SyntaxError as err:
        where = Path(err.filename or "").relative_to(root).as_posix()
        return [f"{where}:{err.lineno}: cannot parse: {err.msg}"]
    marks = [*_marks_in_markup(root), *_marks_in_python(root, trees)]
    return [v for mark in marks if (v := _violation(mark, catalog.get(mark.key))) is not None]


def main(argv: Sequence[str]) -> int:
    return report(_violations(parse_root("check_translations", argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
