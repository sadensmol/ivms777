"""The offline lookup of a pinned model's weights, in a loader child (design §4.1, §8.1).

It asks the Hub cache for exactly the files the model's download fetches: the catalog
`files` of the pinned entry, or the whole snapshot when the entry names none. A cached
snapshot whose saved repo listing names files the download never fetched is then not
refused. Module scope imports no `huggingface_hub`; only the call does.
"""

from pathlib import Path

from models.catalog import pinned_entry


def local_snapshot(repo: str, revision: str) -> Path:
    """The folder of the pinned snapshot `revision` of `repo` on disk; never downloads.

    Raises `RuntimeError` for a revision the catalog does not declare, and the Hub's
    `LocalEntryNotFoundError` when the files are not on disk."""
    from huggingface_hub import snapshot_download

    files = pinned_entry(revision).files
    allow = {"allow_patterns": list(files)} if files else {}
    return Path(snapshot_download(repo, revision=revision, local_files_only=True, **allow))
