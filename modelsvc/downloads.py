"""Fetching model weights on demand, inside the `models` service (design §4.1).

The service owns the model files, so it owns the downloads: `app` only asks for one
and polls the progress back through `GET /models/catalog`. A download holds **no**
scheduler slot and loads **no** model — it is bytes to disk, nothing more, so it
never blocks inference.

Two shapes:

- **GGUF** — a streaming HTTP GET into `data_dir/models`, the same directory
  `llama-server` is pointed at and `scripts/llama-server-entrypoint.sh` /
  `make llama-mac` populate. Written to `<name>.part` and renamed on success, so a
  killed download never leaves a truncated file that the presence probe would call
  "ready".
- **Hugging Face** — `snapshot_download` into the HF cache, the same place
  `transformers` looks. Imported lazily inside the fetcher: the `models` PARENT
  process must stay torch-free (§8.1), and `huggingface_hub` is cheap but there is
  no reason to import it before a download is asked for. It exposes no progress
  callback, so a watcher thread reads the growing `blobs/` directory instead —
  a multi-GB pull that shows 0% until it finishes looks exactly like a stall.

"Downloaded" is always a **path/cache probe**, never a flag — a manually placed
GGUF counts, and the state survives a service restart with no bookkeeping.

A loader child never downloads (§8.1): `ensure` runs before every child starts. The
Hub cache probe trusts a half download (the snapshot folder and its small files exist
before the weights finish), so the first `ensure` of a Hub model in a service run
fetches the full snapshot in the background, with no time limit, and only a finished
fetch lets the child start.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from models.catalog import GgufSource, HfSource, ModelEntry, UrlSource

Progress = Callable[[int, int], None]

log = logging.getLogger(__name__)

_GB = 1024**3


class WeightsNotReady(RuntimeError):
    """A model's weights are not complete on disk yet: they are downloading, or their
    download failed. The message names the model and the progress or the reason."""


def _hf_url(repo: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{file}"


def _http_fetch(url: str, dest: Path, progress: Progress) -> None:
    import httpx

    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        done = 0
        with part.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
                done += len(chunk)
                progress(done, total)
    part.rename(dest)  # atomic: the file appears only when it is complete


def _pin(revision: str | None) -> dict:
    """`revision=` only for a pinned entry, so an unpinned one makes today's calls."""
    return {} if revision is None else {"revision": revision}


def _allow(patterns: list[str] | None) -> dict:
    """`allow_patterns=` only for an entry that declares its files (`ModelEntry.files`),
    so any other entry fetches the whole snapshot with today's calls."""
    return {"allow_patterns": patterns} if patterns else {}


def _hf_snapshot(
    repo: str, revision: str | None = None, *, allow_patterns: list[str] | None = None
) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, **_pin(revision), **_allow(allow_patterns))


def _hf_cache_dir(repo: str) -> Path:
    # `models--<org>--<name>` is the documented cache layout. Spelled out rather
    # than imported: `repo_folder_name` has moved between private modules across
    # huggingface_hub releases, and an ImportError here would break downloads.
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"


def _hf_total_bytes(
    repo: str, revision: str | None = None, *, allow_patterns: list[str] | None = None
) -> int:
    """The real size of what the snapshot fetches, so the bar has a true denominator
    instead of the catalog's rounded estimate."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True, **_pin(revision))
    return sum(
        sibling.size or 0
        for sibling in (info.siblings or ())
        if not allow_patterns or sibling.rfilename in allow_patterns
    )


def _blob_bytes(cache_dir: Path) -> int:
    """Bytes fetched so far for one repo.

    Only `blobs/` is counted, and only real files: `snapshots/` holds SYMLINKS to
    the same blobs, so walking the whole tree would double every byte. The
    in-flight `<hash>.incomplete` file lives in `blobs/` too, which is what makes
    this readable mid-download.
    """
    blobs = cache_dir / "blobs"
    if not blobs.is_dir():
        return 0
    return sum(
        f.stat().st_size for f in blobs.iterdir() if f.is_file() and not f.is_symlink()
    )


def _hf_fetch(
    repo: str,
    progress: Progress,
    *,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
    snapshot: Callable[..., None] = _hf_snapshot,
    cache_dir: Callable[[str], Path] = _hf_cache_dir,
    total_bytes: Callable[..., int] = _hf_total_bytes,
    interval: float = 1.0,
) -> None:
    """`snapshot_download` takes no progress callback and its internal tqdm classes
    are private, so progress is READ OFF THE CACHE DIRECTORY it is filling by a
    watcher thread. A 4 GB pull otherwise shows 0% until it finishes, which is
    indistinguishable from a stall (§4.1)."""
    directory = cache_dir(repo)
    try:
        total = total_bytes(repo, **_pin(revision), **_allow(allow_patterns))
    except Exception:  # noqa: BLE001 - a metadata miss must not fail the download
        total = 0
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(interval):
            progress(_blob_bytes(directory), total)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        snapshot(repo, **_pin(revision), **_allow(allow_patterns))
    finally:
        stop.set()
        watcher.join(timeout=5)
    # The final read is the authority: the watcher may have missed the last chunk,
    # and `total` is 0 when the metadata call failed.
    done = _blob_bytes(directory)
    progress(done, total or done)


def _hf_cache_bytes(repo: str) -> int:
    return _blob_bytes(_hf_cache_dir(repo))


def _hf_present(
    repo: str, revision: str | None = None, *, allow_patterns: list[str] | None = None
) -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo, local_files_only=True, **_pin(revision), **_allow(allow_patterns))
    except Exception:  # noqa: BLE001 - any miss means "not cached", which is not an error
        return False
    return True


def _spawn(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True).start()


class Downloads:
    def __init__(
        self,
        model_dir: Path,
        *,
        http_fetch: Callable[[str, Path, Progress], None] = _http_fetch,
        hf_fetch: Callable[..., None] = _hf_fetch,
        hf_present: Callable[..., bool] = _hf_present,
        hf_bytes: Callable[[str], int] = _hf_cache_bytes,
        spawn: Callable[[Callable[[], None]], None] = _spawn,
    ) -> None:
        self._dir = Path(model_dir)
        self._http_fetch = http_fetch
        self._hf_fetch = hf_fetch
        self._hf_present = hf_present
        self._hf_bytes = hf_bytes
        self._spawn = spawn
        self._lock = threading.Lock()
        self._ended = threading.Condition(self._lock)
        # source id -> {"bytes", "total", "error", "running"}
        self._state: dict[str, dict] = {}
        # Source ids whose files a fetch or a probe proved complete in this service run.
        self._verified: set[str] = set()

    # --- identity ------------------------------------------------------------
    @staticmethod
    def _source_id(entry: ModelEntry) -> str:
        source = entry.source
        if isinstance(source, UrlSource):
            return f"url:{source.url}"
        if isinstance(source, GgufSource):
            return f"gguf:{source.repo}/{source.file}+{source.mmproj_file or ''}"
        if isinstance(source, HfSource):
            # A pinned entry is its own download: another commit of the same repo is
            # not this one.
            if source.revision is not None:
                return f"hf:{source.repo}@{source.revision}"
            return f"hf:{source.repo}"
        raise TypeError(f"unknown source: {source!r}")

    def _files(self, entry: ModelEntry) -> list[tuple[str, Path]]:
        """`(url, destination)` for every file a GGUF entry needs."""
        source = entry.source
        assert isinstance(source, GgufSource)
        files = [(_hf_url(source.repo, source.file), self._dir / source.file)]
        if source.mmproj_file:
            repo = source.mmproj_repo or source.repo
            files.append((_hf_url(repo, source.mmproj_file), self._dir / source.mmproj_file))
        return files

    # --- state ---------------------------------------------------------------
    def is_present(self, entry: ModelEntry) -> bool:
        source = entry.source
        if isinstance(source, UrlSource):
            return (self._dir / source.file).exists()
        if isinstance(source, GgufSource):
            return all(dest.exists() for _, dest in self._files(entry))
        if isinstance(source, HfSource):
            return self._hf_present(
                source.repo, **_pin(source.revision), **_allow(list(entry.files))
            )
        raise TypeError(f"unknown source: {source!r}")

    def present_bytes(self, entry: ModelEntry) -> int:
        """Bytes of this entry ALREADY on disk, complete or not.

        The `caption` and `planner` entries for one model share their weights file
        and differ only by the vision projector, so the same model reads "on disk"
        in one slot and "absent" in the other. Reporting what is already there lets
        the popup offer the REMAINDER instead of the whole multi-GB download (§13).
        """
        source = entry.source
        if isinstance(source, UrlSource):
            dest = self._dir / source.file
            return dest.stat().st_size if dest.exists() else 0
        if isinstance(source, GgufSource):
            return sum(dest.stat().st_size for _, dest in self._files(entry) if dest.exists())
        if isinstance(source, HfSource):
            return self._hf_bytes(source.repo)
        raise TypeError(f"unknown source: {source!r}")

    def status(self, entry: ModelEntry) -> dict:
        total_guess = entry.size_mb * 1024 * 1024
        with self._lock:
            state = dict(self._state.get(self._source_id(entry), {}))
        if state.get("running"):
            return {
                "state": "downloading",
                "bytes": state.get("bytes", 0),
                "total": state.get("total") or total_guess,
                "error": None,
            }
        if self.is_present(entry):
            total = state.get("total") or total_guess
            return {"state": "ready", "bytes": total, "total": total, "error": None}
        if state.get("error"):
            return {
                "state": "error",
                "bytes": state.get("bytes", 0),
                "total": state.get("total") or total_guess,
                "error": state["error"],
            }
        return {
            "state": "absent",
            "bytes": self.present_bytes(entry),
            "total": total_guess,
            "error": None,
        }

    # --- fetching ------------------------------------------------------------
    def ensure(self, entry: ModelEntry, *, wait_s: float = 10.0) -> None:
        """Return when the entry's weights are complete on disk; otherwise download them
        in the background and raise `WeightsNotReady` with the progress or the reason.

        Waits up to `wait_s` only for a fetch this call started: a complete cache checks
        in about a second, and the caller holds the GPU slot while it waits."""
        source_id = self._source_id(entry)  # TypeError on an unknown source
        with self._lock:
            if source_id in self._verified:
                return
        if not isinstance(entry.source, HfSource) and self.is_present(entry):
            with self._lock:
                self._verified.add(source_id)
            return
        with self._lock:
            started = not self._state.get(source_id, {}).get("running")
            if started:
                self._state[source_id] = {"bytes": 0, "total": 0, "error": None, "running": True}
        if started:
            log.info("download for a load started: %s %s (%s)", entry.slot, entry.key, source_id)
            self._spawn(lambda: self._run(entry, source_id))
            with self._ended:
                self._ended.wait_for(
                    lambda: not self._state[source_id]["running"], timeout=wait_s
                )
        with self._lock:
            if source_id in self._verified:
                return
            state = dict(self._state[source_id])
        if state["running"]:
            total = state.get("total") or entry.size_mb * 1024 * 1024
            raise WeightsNotReady(
                f"{entry.display} is downloading ({state.get('bytes', 0) / _GB:.1f} of "
                f"{total / _GB:.1f} GB); it loads when the download ends"
            )
        # An offline board cannot check the snapshot; the files it already has still load.
        if self.is_present(entry):
            with self._lock:
                self._verified.add(source_id)
            return
        raise WeightsNotReady(
            f"{entry.display} could not download: {state['error']}; the next request tries again"
        )

    def start(self, entry: ModelEntry) -> None:
        """Idempotent: already on disk, or already in flight, is a no-op."""
        source_id = self._source_id(entry)  # TypeError on an unknown source
        if self.is_present(entry):
            return
        with self._lock:
            if self._state.get(source_id, {}).get("running"):
                return
            self._state[source_id] = {"bytes": 0, "total": 0, "error": None, "running": True}
        self._spawn(lambda: self._run(entry, source_id))

    def _run(self, entry: ModelEntry, source_id: str) -> None:
        def progress(done: int, total: int) -> None:
            with self._lock:
                state = self._state.setdefault(source_id, {})
                state["bytes"] = done
                if total:
                    state["total"] = total

        try:
            source = entry.source
            if isinstance(source, GgufSource):
                for url, dest in self._files(entry):
                    if dest.exists():
                        continue
                    self._http_fetch(url, dest, progress)
            elif isinstance(source, UrlSource):
                # One plain file on someone else's host — the same streaming fetcher
                # the GGUF path uses, so it also gets the atomic `.part` rename.
                self._http_fetch(source.url, self._dir / source.file, progress)
            else:
                self._hf_fetch(
                    source.repo, progress, **_pin(source.revision), **_allow(list(entry.files))
                )
            error = None
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
            error = f"{type(exc).__name__}: {exc}"
        log.info("download ended: %s %s (%s): %s", entry.slot, entry.key, source_id,
                 error or "complete")
        with self._ended:
            state = self._state.setdefault(source_id, {})
            state["running"] = False
            state["error"] = error
            if error is None:
                self._verified.add(source_id)
            self._ended.notify_all()
