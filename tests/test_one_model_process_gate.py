"""Enforcement gate for "one model process, never twice" (CLAUDE.md, design
§5.1, plan 15 task 9). `app`/`worker`/`ingest`/`chat`/`search`/`web` are thin
HTTP clients of the `models` service — they must NEVER import torch,
transformers, or bitsandbytes (directly or transitively), never import
`embedding.siglip` (the real SigLIP lives only in the service), and never
construct `inference.client.OpenAICompatClient` or read
`Settings.inference_base_url` (only `modelsvc` may talk to Ollama directly).

Two complementary checks, both required — each catches what the other misses:

- The RUNTIME gate proves the actual import graph, as executed, never pulls a
  heavy lib into `sys.modules` — including via a lazy import that fires at
  module load time from somewhere deep in the call graph.
- The STATIC gate proves it by reading source, so it also catches a forbidden
  import sitting in a branch/try-except that today's runtime gate happens not
  to execute (e.g. an `except ImportError: import torch` fallback nobody hit
  yet). A future violation trips whichever check reaches it first — most will
  trip both.
"""
import ast
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from scripts import check_model_boundaries

REPO_ROOT = Path(__file__).resolve().parent.parent

# Files that may import torch/transformers/bitsandbytes and build the Ollama
# client directly — the `models` service side of the codebase (design §5.1).
# `modelsvc/` itself is never scanned at all: only the dirs listed in
# `_thin_client_files` below are walked.
_EXEMPT_FILES = {
    REPO_ROOT / "embedding" / "siglip.py",
    REPO_ROOT / "embedding" / "text_embedder.py",  # caption-text embedder, models-service-only
    REPO_ROOT / "embedding" / "face_model.py",  # the face child, models-service-only (§4.1)
    REPO_ROOT / "inference" / "client.py",
}

_FORBIDDEN_TOP_MODULES = {"torch", "transformers", "bitsandbytes", "onnx", "onnx2torch"}


def _thin_client_files() -> list[Path]:
    files = [REPO_ROOT / "config.py"]
    for d in ("chat", "search", "ingest", "web", "albums", "storage", "db", "embedding",
              "inference", "feed", "player"):
        files += sorted((REPO_ROOT / d).rglob("*.py"))
    return [p for p in files if p not in _EXEMPT_FILES and "__pycache__" not in p.parts]


def _violations_in_file(path: Path) -> list[str]:
    rel = path.relative_to(REPO_ROOT)
    tree = ast.parse(path.read_text(), filename=str(path))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_TOP_MODULES:
                    violations.append(
                        f"{rel}:{node.lineno}: `import {alias.name}` — thin-client code must not import {top}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if top in _FORBIDDEN_TOP_MODULES:
                violations.append(
                    f"{rel}:{node.lineno}: `from {mod} import ...` — thin-client code must not import {top}"
                )
            elif mod == "embedding.siglip":
                violations.append(
                    f"{rel}:{node.lineno}: `from embedding.siglip import ...` — SigLIP lives only in the"
                    " models service, never in a thin client"
                )
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name == "OpenAICompatClient":
                violations.append(
                    f"{rel}:{node.lineno}: constructs `OpenAICompatClient(...)` — only the models"
                    " service may build the Ollama client"
                )
        elif isinstance(node, ast.Attribute) and node.attr == "inference_base_url":
            violations.append(
                f"{rel}:{node.lineno}: accesses `.inference_base_url` — only the models service"
                " reads it and talks to Ollama directly"
            )
    return violations


def test_thin_client_source_never_imports_heavy_libs_or_builds_ollama_client():
    # 1b — static AST gate (design §5.1, CLAUDE.md "One model process"): walk
    # every .py under the thin-client set and assert none of them imports
    # torch/transformers/bitsandbytes/embedding.siglip, or constructs the
    # Ollama client / reads its base url directly (Task-4 parked minor).
    violations = []
    for path in _thin_client_files():
        violations += _violations_in_file(path)
    assert not violations, "one-model-process violation(s):\n" + "\n".join(violations)


def test_thin_client_entrypoints_never_load_torch_transformers_bitsandbytes():
    # 1a — runtime gate, in a FRESH subprocess (mirrors tests/test_coordinator_noop.py):
    # pytest's own collection may import tests that legitimately pull torch
    # (test_siglip_release.py, etc.), which would pollute sys.modules for an
    # in-process check. Importing the actual thin-client entrypoints here
    # proves no lazy import fires a heavy lib at module load time.
    script = (
        "import config, web.deps, web.app, ingest.cli, ingest.pipeline\n"
        "import chat.agent, chat.retrieve, search.retriever, search.semantic\n"
        "import sys\n"
        "loaded = sys.modules.keys() & {'torch', 'transformers', 'bitsandbytes', 'onnx', 'onnx2torch'}\n"
        "assert not loaded, f'heavy lib(s) pulled in via thin-client import graph: {sorted(loaded)}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT, check=False,
    )
    assert result.returncode == 0, result.stderr


def _imported_tops(nodes) -> set[str]:
    tops = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            tops |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            tops.add(node.module.split(".")[0])
    return tops


def _module_scope_nodes(tree: ast.Module) -> list[ast.AST]:
    # Every node outside a function body: what runs when the module is imported.
    nodes, stack = [], list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes


def test_only_the_face_child_converts_onnx_and_only_inside_a_function():
    # AC3: the face child (`embedding/face_model.py`) is the one file that imports
    # onnx2torch, and it imports torch, onnx and onnx2torch only when the child loads.
    face_model = REPO_ROOT / "embedding" / "face_model.py"
    importers = set()
    sources = list(REPO_ROOT.glob("*.py"))
    for folder in REPO_ROOT.iterdir():
        if folder.is_dir() and not folder.name.startswith((".", "_")) and folder.name != "tests":
            sources += folder.rglob("*.py")
    for path in sources:
        if "onnx2torch" in _imported_tops(ast.walk(ast.parse(path.read_text()))):
            importers.add(path)
    assert importers == {face_model}

    tree = ast.parse(face_model.read_text())
    assert not _imported_tops(_module_scope_nodes(tree)) & {"torch", "onnx", "onnx2torch"}


_FACE_CHILD = "embedding/face_model.py"
_CONVERTING_FACE_CHILD = (
    "def load_face_model(path):\n"
    "    import onnx\n"
    "    import torch\n"
    "    from onnx2torch import convert\n"
    "    return convert(onnx.load(path)).to(torch.device(\"cpu\"))\n"
)
_NON_CONVERTING_FACE_CHILD = "def load_face_model(path):\n    return path\n"
_VALID_TREE = {
    "config.py": "from pathlib import Path\n",
    "web/app.py": "import json\n",
    _FACE_CHILD: _CONVERTING_FACE_CHILD,
}


def _write_tree(root: Path, overrides: Mapping[str, str | None]) -> None:
    for rel, source in {**_VALID_TREE, **overrides}.items():
        if source is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="clean-tree"),
        pytest.param(
            {"embedding/siglip.py": "import torch\nfrom transformers import AutoModel\n"},
            id="exempt-siglip",
        ),
        pytest.param(
            {"embedding/text_embedder.py": "from transformers import AutoTokenizer\n"},
            id="exempt-text-embedder",
        ),
        pytest.param(
            {
                "inference/client.py": (
                    "class OpenAICompatClient:\n"
                    "    def __init__(self, settings):\n"
                    "        self.url = settings.inference_base_url\n"
                    "\n"
                    "\n"
                    "def build(settings):\n"
                    "    return OpenAICompatClient(settings)\n"
                )
            },
            id="exempt-inference-client",
        ),
        pytest.param(
            {
                "modelsvc/backend.py": (
                    "import torch\n"
                    "from inference.client import OpenAICompatClient\n"
                    "\n"
                    "inf = OpenAICompatClient(settings.inference_base_url)\n"
                )
            },
            id="unscanned-models-service",
        ),
        pytest.param(
            {
                "tests/test_face.py": "import onnx2torch\n",
                ".venv/lib/onnx2torch/converter.py": "from onnx2torch.utils import graph\n",
            },
            id="converter-rule-skips-tests-and-hidden-dirs",
        ),
    ],
)
def test_model_boundary_lint_accepts_tree(
    tmp_path: Path, overrides: Mapping[str, str | None]
) -> None:
    _write_tree(tmp_path, overrides)

    assert check_model_boundaries.main(["--root", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    ("overrides", "path", "line", "rule_terms"),
    [
        pytest.param(
            {"web/example.py": "import torch\n"}, "web/example.py", 1, ("torch",),
            id="import-heavy-module",
        ),
        pytest.param(
            {"chat/agent.py": "import json\nfrom transformers.pipelines import pipeline\n"},
            "chat/agent.py", 2, ("transformers",),
            id="from-import-heavy-module",
        ),
        pytest.param(
            {"search/semantic.py": "import bitsandbytes.nn as bnb\n"},
            "search/semantic.py", 1, ("bitsandbytes",),
            id="import-dotted-heavy-module",
        ),
        pytest.param(
            {"ingest/pipeline.py": "try:\n    import fastembed\nexcept ImportError:\n    import torch\n"},
            "ingest/pipeline.py", 4, ("torch",),
            id="heavy-import-in-except-fallback",
        ),
        pytest.param(
            {
                "db/store.py": (
                    "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n"
                    "    from onnx import ModelProto\n"
                )
            },
            "db/store.py", 4, ("onnx",),
            id="heavy-import-in-type-checking-branch",
        ),
        pytest.param(
            {"feed/build.py": "def render():\n    import torch\n    return torch\n"},
            "feed/build.py", 2, ("torch",),
            id="heavy-import-inside-function",
        ),
        pytest.param(
            {"storage/blobs.py": "import onnx2torch\n"}, "storage/blobs.py", 1, ("onnx2torch",),
            id="thin-client-imports-converter",
        ),
        pytest.param(
            {"embedding/captions.py": "import transformers\n"},
            "embedding/captions.py", 1, ("transformers",),
            id="heavy-import-in-non-exempt-embedding-file",
        ),
        pytest.param(
            {"web/photos.py": "from embedding.siglip import SigLIP\n"},
            "web/photos.py", 1, ("embedding.siglip",),
            id="thin-client-imports-siglip",
        ),
        pytest.param(
            {
                "config.py": (
                    "from inference.client import OpenAICompatClient\n\n"
                    "client = OpenAICompatClient(\"http://ollama\")\n"
                )
            },
            "config.py", 3, ("OpenAICompatClient",),
            id="construct-client-by-name",
        ),
        pytest.param(
            {
                "albums/sync.py": (
                    "from inference import client\n\n"
                    "inf = client.OpenAICompatClient(\"http://ollama\")\n"
                )
            },
            "albums/sync.py", 3, ("OpenAICompatClient",),
            id="construct-client-by-attribute",
        ),
        pytest.param(
            {"inference/stream.py": "def base(settings):\n    return settings.inference_base_url\n"},
            "inference/stream.py", 2, ("inference_base_url",),
            id="read-inference-base-url",
        ),
        pytest.param(
            {"player/serve.py": "from torch import nn\n"}, "player/serve.py", 1, ("torch",),
            id="player-imports-heavy-module",
        ),
        pytest.param(
            {"scripts/convert.py": "def run():\n    from onnx2torch import convert\n    return convert\n"},
            "scripts/convert.py", 2, ("onnx2torch",),
            id="converter-import-outside-face-child",
        ),
        pytest.param(
            {"embedding/siglip.py": "import torch\nimport onnx2torch\n"},
            "embedding/siglip.py", 2, ("onnx2torch",),
            id="converter-import-in-exempt-non-face-file",
        ),
        pytest.param(
            {_FACE_CHILD: f"import torch\n\n\n{_CONVERTING_FACE_CHILD}"},
            _FACE_CHILD, 1, ("torch",),
            id="face-child-heavy-import-at-module-scope",
        ),
        pytest.param(
            {
                _FACE_CHILD: (
                    "try:\n    import onnx\nexcept ImportError:\n    onnx = None\n\n\n"
                    f"{_CONVERTING_FACE_CHILD}"
                )
            },
            _FACE_CHILD, 2, ("onnx",),
            id="face-child-heavy-import-in-module-scope-branch",
        ),
        pytest.param(
            {_FACE_CHILD: _NON_CONVERTING_FACE_CHILD}, _FACE_CHILD, None, ("onnx2torch", "convert"),
            id="face-child-without-converter",
        ),
        pytest.param(
            {_FACE_CHILD: None}, _FACE_CHILD, None, ("onnx2torch", "convert"),
            id="face-child-missing",
        ),
    ],
)
def test_model_boundary_lint_refuses_violation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: Mapping[str, str | None],
    path: str,
    line: int | None,
    rule_terms: tuple[str, ...],
) -> None:
    _write_tree(tmp_path, overrides)

    status = check_model_boundaries.main(["--root", str(tmp_path)])

    assert status == 1
    location = path if line is None else f"{path}:{line}"
    diagnostics = [d for d in capsys.readouterr().err.splitlines() if location in d]
    assert any(any(t.lower() in d.lower() for t in rule_terms) for d in diagnostics), diagnostics
