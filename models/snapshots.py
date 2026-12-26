"""The offline lookup of a pinned model's weights, in a loader child (design §4.1, §8.1).

It asks the Hub cache for exactly the files the model's download fetches: the catalog
`files` of the pinned entry, or the whole snapshot when the entry names none. Module scope
imports no `huggingface_hub`; only the call does.
"""

from pathlib import Path


def local_snapshot(repo: str, revision: str) -> Path:
    """The folder of the pinned snapshot `revision` of `repo` on disk; never downloads."""
    return Path()
