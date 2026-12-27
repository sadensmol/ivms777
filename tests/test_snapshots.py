"""The offline lookup of a pinned model's weights (`models/snapshots.py`, design §4.1, §8.1).

The real `huggingface_hub`, no network, and a cache written in the library's own layout:
the snapshot files and the saved list of every file in the repo (`trees/<commit>.json`).
A cache that holds exactly what the download fetched must load.
"""

import json
import socket
from collections.abc import Sequence
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import IncompleteSnapshotError, LocalEntryNotFoundError

from config import Settings
from models.catalog import (
    CATALOG,
    FACE_MODELS,
    SPEAKER_EMBEDDERS,
    TRANSCRIBERS,
    HfSource,
    ModelEntry,
)
from models.snapshots import local_snapshot
from modelsvc.downloads import Downloads
from scripts.fetch_models import _fetch

PINNED = [
    entry for entry in (*CATALOG, *TRANSCRIBERS, *SPEAKER_EMBEDDERS, *FACE_MODELS)
    if isinstance(entry.source, HfSource) and entry.source.revision
]
OTHER_REPO_FILES = ("armnn/detection/model.onnx", "rknpu/detection/model.rknn", "README.md")
FACE = FACE_MODELS[0]
UNDECLARED_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _refuse_network(*args, **kwargs):
    raise OSError("the test has no network")


@pytest.fixture
def hub_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(socket.socket, "connect", _refuse_network)
    return cache.resolve()


def _write_cache(cache: Path, repo: str, revision: str, *, listed: Sequence[str],
                 present: Sequence[str]) -> Path:
    storage = cache / f"models--{repo.replace('/', '--')}"
    snapshot = storage / "snapshots" / revision
    for name in present:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    tree = storage / "trees" / f"{revision}.json"
    tree.parent.mkdir(parents=True)
    files = {name: {"size": len(name.encode()), "blob_id": "0" * 40} for name in listed}
    tree.write_text(json.dumps({"format_version": 1, "files": files}), encoding="utf-8")
    return snapshot


@pytest.mark.parametrize("entry", PINNED, ids=lambda entry: entry.key)
def test_the_lookup_returns_the_pinned_snapshot_of_a_cache_with_what_the_download_fetched(
    entry: ModelEntry, hub_cache: Path
):
    source = entry.source
    listed = (*entry.files, *OTHER_REPO_FILES)
    snapshot = _write_cache(hub_cache, source.repo, source.revision, listed=listed,
                            present=entry.files or listed)
    if entry.files:
        whole_lookup = None
        try:
            snapshot_download(source.repo, revision=source.revision, local_files_only=True)
        except IncompleteSnapshotError as error:
            whole_lookup = error
        assert whole_lookup is not None, "the cache must hold a partial snapshot"

    assert local_snapshot(source.repo, source.revision) == snapshot


@pytest.mark.parametrize("present", [
    pytest.param(FACE.files[:1], id="a-declared-file-missing"),
    pytest.param((), id="no-snapshot-folder"),
])
def test_a_cache_without_every_declared_file_is_not_on_disk(
    present: Sequence[str], hub_cache: Path
):
    source = FACE.source
    _write_cache(hub_cache, source.repo, source.revision,
                 listed=(*FACE.files, *OTHER_REPO_FILES), present=present)

    refusal = None
    try:
        local_snapshot(source.repo, source.revision)
    except LocalEntryNotFoundError as error:
        refusal = error

    assert refusal is not None


def test_a_revision_the_catalog_does_not_declare_is_refused_with_its_name(hub_cache: Path):
    listed = (*FACE.files, *OTHER_REPO_FILES)
    _write_cache(hub_cache, FACE.source.repo, UNDECLARED_REVISION, listed=listed,
                 present=listed)

    refusal = ""
    try:
        local_snapshot(FACE.source.repo, UNDECLARED_REVISION)
    except RuntimeError as error:
        refusal = str(error)

    assert UNDECLARED_REVISION in refusal


@pytest.mark.parametrize("entry", PINNED, ids=lambda entry: entry.key)
def test_the_lookup_asks_for_the_files_that_the_download_fetches(
    entry: ModelEntry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = entry.source
    lookups: list[dict] = []

    def lookup(*args, **options):
        lookups.append(options)
        return str(tmp_path / "snapshots" / source.revision)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lookup)
    local_snapshot(source.repo, source.revision)

    prefetches: list[dict] = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda *args, **options: prefetches.append(options))
    _fetch(f"{source.repo}@{source.revision}",
           Settings(data_dir=tmp_path, profile=entry.profiles[0]))

    fetches: list[dict] = []
    Downloads(
        tmp_path,
        hf_fetch=lambda repo, progress, **options: fetches.append(options),
        hf_present=lambda repo, **options: False,
        hf_bytes=lambda repo: 0,
        spawn=lambda fn: fn(),
    ).start(entry)

    assert len(lookups) == 1
    assert lookups[0].get("local_files_only") is True
    assert lookups[0].get("revision") == source.revision
    asked = lookups[0].get("allow_patterns")
    assert asked == (list(entry.files) or None)
    assert [options.get("allow_patterns") for options in prefetches] == [asked]
    assert [options.get("allow_patterns") for options in fetches] == [asked]
