"""Static half of the one-model-process gate (CLAUDE.md, design §5.1).

Thin-client code (`config.py` and the folders in `_THIN_CLIENT_DIRS`) never imports a heavy
AI library or `embedding.siglip`, never builds `OpenAICompatClient` and never reads
`inference_base_url`. Only the face child converts ONNX models, and only inside a function.
It reads source, so it also catches an import in a branch that no runtime check executes.

Run as `python -m scripts.check_model_boundaries --root <repo>`: exit 0 when the tree keeps
the boundaries, 1 with one `path:line: …` line per violation on stderr.
"""

import argparse
import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

_HEAVY_MODULES = frozenset({"torch", "transformers", "bitsandbytes", "onnx", "onnx2torch"})
_FACE_CHILD_HEAVY_MODULES = frozenset({"torch", "onnx", "onnx2torch"})
_CONVERTER = "onnx2torch"
_FACE_CHILD = "embedding/face_model.py"
_THIN_CLIENT_DIRS = (
    "chat", "search", "ingest", "web", "albums", "storage", "db", "embedding", "inference",
    "feed", "player",
)
_MODELS_SERVICE_FILES = frozenset(
    {"embedding/siglip.py", "embedding/text_embedder.py", _FACE_CHILD, "inference/client.py"}
)


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _python_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*.py") if "__pycache__" not in p.parts)


def _thin_client_files(root: Path) -> list[Path]:
    files = [root / "config.py"] if (root / "config.py").is_file() else []
    for folder in _THIN_CLIENT_DIRS:
        files += _python_files(root / folder)
    return [p for p in files if _rel(root, p) not in _MODELS_SERVICE_FILES]


def _project_files(root: Path) -> list[Path]:
    files = sorted(root.glob("*.py"))
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and not folder.name.startswith((".", "_")) and folder.name != "tests":
            files += _python_files(folder)
    return files


def _imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def _top(module: str) -> str:
    return module.split(".")[0]


def _thin_client_violations(rel: str, tree: ast.Module) -> list[str]:
    violations = []
    for node in ast.walk(tree):
        for module in _imported_modules(node):
            if _top(module) in _HEAVY_MODULES:
                violations.append(
                    f"{rel}:{node.lineno}: imports {module}; thin-client code must not import"
                    f" {_top(module)}"
                )
            elif module == "embedding.siglip":
                violations.append(
                    f"{rel}:{node.lineno}: imports embedding.siglip; SigLIP lives only in the"
                    " models service"
                )
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name == "OpenAICompatClient":
                violations.append(
                    f"{rel}:{node.lineno}: constructs OpenAICompatClient; only the models"
                    " service builds the Ollama client"
                )
        elif isinstance(node, ast.Attribute) and node.attr == "inference_base_url":
            violations.append(
                f"{rel}:{node.lineno}: reads inference_base_url; only the models service"
                " talks to Ollama directly"
            )
    return violations


def _module_scope_nodes(tree: ast.Module) -> Iterable[ast.AST]:
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _face_child_violations(tree: ast.Module) -> list[str]:
    violations = []
    for node in _module_scope_nodes(tree):
        for module in _imported_modules(node):
            if _top(module) in _FACE_CHILD_HEAVY_MODULES:
                violations.append(
                    f"{_FACE_CHILD}:{node.lineno}: imports {module} at module scope; the face"
                    " child loads it only inside a function"
                )
    return violations


def _converter_lines(tree: ast.Module) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if any(_top(m) == _CONVERTER for m in _imported_modules(node))
    ]


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _violations(root: Path) -> list[str]:
    trees: dict[Path, ast.Module] = {}
    violations: list[str] = []

    def tree_of(path: Path) -> ast.Module | None:
        if path not in trees:
            try:
                trees[path] = _parse(path)
            except SyntaxError as err:
                violations.append(f"{_rel(root, path)}:{err.lineno}: cannot parse: {err.msg}")
                return None
        return trees[path]

    for path in _thin_client_files(root):
        if (tree := tree_of(path)) is not None:
            violations += _thin_client_violations(_rel(root, path), tree)

    face_child = root / _FACE_CHILD
    converts = False
    for path in _project_files(root):
        if (tree := tree_of(path)) is None:
            continue
        lines = _converter_lines(tree)
        if path == face_child:
            converts = bool(lines)
            continue
        violations += [
            f"{_rel(root, path)}:{line}: imports {_CONVERTER}; only {_FACE_CHILD} converts"
            " ONNX models"
            for line in lines
        ]

    if face_child.is_file() and (tree := tree_of(face_child)) is not None:
        violations += _face_child_violations(tree)
    if not converts:
        violations.append(
            f"{_FACE_CHILD}: does not import {_CONVERTER}; the face child must convert the"
            " ONNX face model"
        )
    return violations


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="check_model_boundaries")
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args(argv).root.resolve()
    violations = _violations(root)
    for violation in violations:
        print(violation, file=sys.stderr)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
