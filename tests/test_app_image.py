"""The `app`/`worker` image ships every package their entry points import (design §5).

The `Dockerfile` copies source packages one by one and the wheel lists them in
`only-include`, so a new top-level package that is not added to both makes the
container fail at import, although every test passes from the repo checkout.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# The modules the image runs: the app (`web.app:app_factory`), the worker
# (`ingest.cli`), the update notice `make run-jetson` runs in the app container and the
# share-link player (`player.app:app_factory`, design §11.4).
ENTRY_MODULES = ("web.app", "ingest.cli", "web.notice", "player.app")
IMPORT_TIMEOUT_S = 120

_LOCAL_TOP_LEVEL = """
import importlib, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve()
for name in sys.argv[2:]:
    importlib.import_module(name)
names = set()
for module in list(sys.modules.values()):
    origin = getattr(module, "__file__", None)
    if not origin:
        continue
    path = Path(origin).resolve()
    if repo in path.parents and ".venv" not in path.parts:
        names.add(path.relative_to(repo).parts[0])
print("\\n".join(sorted(names)))
"""


def _imported_top_level() -> set[str]:
    result = subprocess.run(
        [sys.executable, "-c", _LOCAL_TOP_LEVEL, str(REPO), *ENTRY_MODULES],
        cwd=REPO, capture_output=True, text=True, timeout=IMPORT_TIMEOUT_S, check=True,
    )
    return set(result.stdout.split())


def _dockerfile_copies() -> set[str]:
    copied: set[str] = set()
    for line in (REPO / "Dockerfile").read_text(encoding="utf-8").splitlines():
        match = re.match(r"COPY\s+(?!--)(.+)\s+\S+$", line.strip())
        if match:
            copied.update(match.group(1).split())
    return copied


def test_the_app_image_copies_every_package_the_app_and_worker_import():
    missing = _imported_top_level() - _dockerfile_copies()

    assert missing == set()


def test_the_wheel_includes_every_package_the_app_and_worker_import():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    included = set(project["tool"]["hatch"]["build"]["targets"]["wheel"]["only-include"])

    assert _imported_top_level() - included == set()
