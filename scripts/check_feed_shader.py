"""The effect catalogue and the film shader must not drift (design §11.1).

Every effect and transition `feed/effects.py` offers has a branch in
`web/static/feed-gl.js` (a transition may be named instead), the GLSL `FRAG` template
literal is whole, and no GLSL function is called above its declaration: GLSL has no
forward declarations, so one such call leaves the film canvas black.
"""

import ast
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from scripts.lint_report import parse_root, report

_EFFECTS = "feed/effects.py"
_SHADER = "web/static/feed-gl.js"
_FRAG_START = "const FRAG = `"
_SIGNATURE = re.compile(r"^\s{0,2}(?:float|vec2|vec3|vec4|int|bool)\s+(\w+)\s*\(")
_CALL = re.compile(r"\b(\w+)\s*\(")

type Catalogue = Mapping[str, Mapping[str, object]]


def _catalogues(source: str) -> dict[str, Catalogue]:
    found: dict[str, Catalogue] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id in ("SHOT_EFFECTS", "TRANSITIONS"):
            found[target.id] = ast.literal_eval(value)
    return found


def _ids(pattern: str, script: str) -> set[int]:
    return {int(n) for n in re.findall(pattern, script)}


def _catalogue_violations(catalogues: Mapping[str, Catalogue], script: str) -> list[str]:
    violations = []
    for name in ("SHOT_EFFECTS", "TRANSITIONS"):
        if name not in catalogues:
            violations.append(f"{_EFFECTS}: defines no {name} dict literal")
    effects = _ids(r"\bfx\s*==\s*(\d+)", script) | _ids(r"\bfx\.[xy]\s*==\s*(\d+)", script)
    for name, entry in catalogues.get("SHOT_EFFECTS", {}).items():
        if entry["id"] != 0 and entry["id"] not in effects:
            violations.append(f"{_SHADER}: effect {name} (id {entry['id']}) has no shader branch")
    modes = _ids(r"\buMode\s*==\s*(\d+)", script)
    for name, entry in catalogues.get("TRANSITIONS", {}).items():
        if entry["id"] == 0 or entry["id"] in modes:
            continue
        if not re.search(rf"\b{re.escape(name)}\b", script):
            violations.append(
                f"{_SHADER}: transition {name} (id {entry['id']}) has no uMode branch and is"
                " never named"
            )
    return violations


def _frag_violations(script: str) -> list[str]:
    at = script.find(_FRAG_START)
    if at < 0:
        return [f"{_SHADER}: has no FRAG template literal"]
    line = script.count("\n", 0, at) + 1
    start = at + len(_FRAG_START)
    end = script.find("`", start)
    if end < 0:
        return [f"{_SHADER}:{line}: the FRAG template literal never ends"]
    body = script[start:end]
    violations = []
    if "${" in body:
        violations.append(f"{_SHADER}:{line}: the FRAG template literal interpolates with ${{")
    if not script[end + 1 :].lstrip().startswith(";"):
        violations.append(
            f"{_SHADER}:{line}: the FRAG template literal ends early at a backtick in the shader"
        )
    first_line = script.count("\n", 0, start) + 1
    return violations + _early_call_violations(body.splitlines(), first_line)


def _early_call_violations(lines: Sequence[str], first_line: int) -> list[str]:
    declared: dict[str, int] = {}
    for number, text in enumerate(lines):
        if found := _SIGNATURE.match(text):
            declared.setdefault(found.group(1), number)
    called: dict[str, int] = {}
    for number, text in enumerate(lines):
        if _SIGNATURE.match(text):
            continue
        for name in _CALL.findall(text):
            if name in declared:
                called.setdefault(name, number)
    return [
        f"{_SHADER}:{first_line + call}: GLSL function {name} is called before its declaration"
        f" at line {first_line + declared[name]}"
        for name, call in sorted(called.items(), key=lambda item: item[1])
        if call < declared[name]
    ]


def _violations(root: Path) -> list[str]:
    missing = [rel for rel in (_EFFECTS, _SHADER) if not (root / rel).is_file()]
    if missing:
        return [f"{rel}: missing" for rel in missing]
    try:
        catalogues = _catalogues((root / _EFFECTS).read_text(encoding="utf-8"))
    except (SyntaxError, ValueError) as err:
        return [f"{_EFFECTS}: cannot read the effect catalogues: {err}"]
    script = (root / _SHADER).read_text(encoding="utf-8")
    return _catalogue_violations(catalogues, script) + _frag_violations(script)


def main(argv: Sequence[str]) -> int:
    return report(_violations(parse_root("check_feed_shader", argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
