import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from ingest.jobs import (
    STAGES,
    claim_next,
    complete,
    defer,
    fail,
    fail_for_good,
    requeue_running,
)
from ingest.thumbs import make_thumbnails
from storage.base import Storage


class StageHandler(Protocol):
    def __call__(self, conn: sqlite3.Connection, photo_id: int) -> None: ...


class Preempted(Exception):
    """An interactive workload asked ingest to yield the models (design §8.1)."""


class StageDeferred(Exception):
    """The stage cannot run yet because an earlier stage has not produced its input
    (a clip that is not prepared). The job waits with no attempt counted (§8)."""


class StageCancelled(Exception):
    """The owner cancelled the item while the stage ran; its job stays cancelled (§8)."""


class StageFailedForGood(Exception):
    """The stage failed in a way a retry would only repeat at the same cost; the job
    fails at once with no further attempt (§8)."""


def drain(
    conn: sqlite3.Connection,
    handlers: dict[str, StageHandler],
    stages: tuple[str, ...] = STAGES,
    *,
    should_preempt: Callable[[], bool] = lambda: False,
    budget_s: float | None = None,
) -> dict[str, int]:
    """Run each stage's pending jobs in order. With `budget_s`, a stage claims no
    further job once it has run that many seconds in this call; it always runs at
    least one. `None` drains the stage."""
    completed: dict[str, int] = {}
    for stage in stages:
        handler = handlers.get(stage)
        if handler is None:
            continue
        done = 0
        attempted: set[int] = set()
        started = time.monotonic()
        while True:
            if should_preempt():
                raise Preempted()  # yield BEFORE claiming another photo (§8.1)
            if budget_s is not None and attempted and time.monotonic() - started >= budget_s:
                break
            photo_id = claim_next(conn, stage, exclude=attempted)
            if photo_id is None:
                break
            attempted.add(photo_id)
            try:
                handler(conn, photo_id)
            except Preempted:
                # A mid-photo yield (§8.1): revert the claimed job to pending (not a
                # failed attempt) so it re-runs next pass, then propagate the yield.
                requeue_running(conn, photo_id, stage)
                raise
            except StageDeferred as waiting:
                defer(conn, photo_id, stage, str(waiting))
            except StageCancelled:
                continue
            except StageFailedForGood as error:
                fail_for_good(conn, photo_id, stage, str(error))
            except Exception as error:  # noqa: BLE001 - one bad file must never stall the queue
                fail(conn, photo_id, stage, str(error))
            else:
                complete(conn, photo_id, stage)
                done += 1
        completed[stage] = done
    return completed


def thumbnail_handler(
    originals: Storage,
    derived: Storage,
    grid_px: int,
    detail_px: int,
) -> StageHandler:
    def handle(conn: sqlite3.Connection, photo_id: int) -> None:
        row = conn.execute(
            "SELECT storage_key, content_hash, media_type FROM photos WHERE id = ?", (photo_id,)
        ).fetchone()
        source: Path | None
        if row["media_type"] == "video":
            # A clip's thumbnails are cut from its poster, the first sampled frame.
            poster = conn.execute(
                "SELECT storage_key FROM video_frames WHERE photo_id = ? AND sample_index = 0",
                (photo_id,),
            ).fetchone()
            source = derived.local_path(poster["storage_key"]) if poster is not None else None
            if source is None or not source.is_file():
                raise StageDeferred("the clip has no sampled frames yet")
        else:
            source = originals.local_path(row["storage_key"])
            if source is None or not source.is_file():
                raise FileNotFoundError(row["storage_key"])
        key = make_thumbnails(source, row["content_hash"], derived, grid_px, detail_px)
        conn.execute("UPDATE photos SET thumb_key = ? WHERE id = ?", (key, photo_id))

    return handle
