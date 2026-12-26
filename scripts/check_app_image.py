"""The `app`/`worker` image ships every package their entry points import (design §5).

The `Dockerfile` copies source packages one by one and the wheel lists them in
`only-include`, so a new top-level package missing from either makes the container fail
at import although every test passes from the repo checkout. The entry modules are
imported in a fresh interpreter, so the check sees the real import graph.
"""

import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from scripts.lint_report import parse_root, report

ENTRY_MODULES = ("web.app", "ingest.cli", "web.notice", "player.app")
IMPORT_TIMEOUT_S = 120
_COPY = re.compile(r"COPY\s+(?!--)(.+)\s+\S+$")
_IMPORT_ENTRIES = """
import importlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
failed = {}
for name in sys.argv[2:]:
    try:
        importlib.import_module(name)
    except Exception as err:
        failed[name] = f"{type(err).__name__}: {err}"
names = set()
for module in list(sys.modules.values()):
    origin = getattr(module, "__file__", None)
    if not origin:
        continue
    path = Path(origin).resolve()
    if root in path.parents and ".venv" not in path.relative_to(root).parts:
        names.add(path.relative_to(root).parts[0])
print(json.dumps({"failed": failed, "names": sorted(names)}))
"""


def _dockerfile_copies(dockerfile: str) -> set[str]:
    copied: set[str] = set()
    for line in dockerfile.splitlines():
        if match := _COPY.match(line.strip()):
            copied.update(match.group(1).split())
    return copied


def _wheel_includes(pyproject: str) -> set[str]:
    wheel = tomllib.loads(pyproject).get("tool", {}).get("hatch", {}).get("build", {})
    return set(wheel.get("targets", {}).get("wheel", {}).get("only-include", []))


def _violations(root: Path) -> list[str]:
    missing = [rel for rel in ("Dockerfile", "pyproject.toml") if not (root / rel).is_file()]
    if missing:
        return [f"{rel}: missing" for rel in missing]
    try:
        done = subprocess.run(
            [sys.executable, "-B", "-c", _IMPORT_ENTRIES, str(root), *ENTRY_MODULES],
            cwd=root, capture_output=True, text=True, timeout=IMPORT_TIMEOUT_S, check=True,
        )
    except subprocess.TimeoutExpired:
        modules = ", ".join(ENTRY_MODULES)
        return [f"{modules}: importing the entry modules took over {IMPORT_TIMEOUT_S} s"]
    except subprocess.CalledProcessError as err:
        return [f"{', '.join(ENTRY_MODULES)}: cannot import the entry modules: {err.stderr}"]
    imported = json.loads(done.stdout)
    violations = [
        f"{name}: the entry module cannot be imported: {reason}"
        for name, reason in imported["failed"].items()
    ]
    copied = _dockerfile_copies((root / "Dockerfile").read_text(encoding="utf-8"))
    included = _wheel_includes((root / "pyproject.toml").read_text(encoding="utf-8"))
    for name in imported["names"]:
        if name not in copied:
            violations.append(f"Dockerfile: the app image does not copy {name}")
        if name not in included:
            violations.append(f"pyproject.toml: the wheel only-include does not list {name}")
    return violations


def main(argv: Sequence[str]) -> int:
    return report(_violations(parse_root("check_app_image", argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
