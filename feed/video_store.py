"""Generated videos in the library (design §6, §11.2).

A video is a library item the app MADE from a memory's film or from a typed story (a row
with no memory). It lives in its own `videos` table, never in `photos`, so no ingest
stage, search, organizer, memory build or stage-2 plan can read it. One memory and
language keeps at most one ready video: a new one replaces it only once it is finished.
Every ready story video is kept.

No models, no HTTP: this module is a thin client (CLAUDE.md § "One model process").
"""

import json
import logging
import sqlite3
from dataclasses import dataclass, field

from storage.base import Storage

logger = logging.getLogger(__name__)

NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%SZ','now')"
_COLUMNS = ("id, owner_id, group_id, language, title, generated, status, error, storage_key,"
            " poster_key, seconds, width, height, bytes, model, decisions_json, created_at")


@dataclass(frozen=True, slots=True, kw_only=True)
class Video:
    id: int
    owner_id: int
    group_id: int | None   # the memory it was made from (gone since, or None: a story video)
    language: str
    title: str
    generated: bool
    status: str            # "running" | "ready" | "failed"
    error: str | None
    storage_key: str | None
    poster_key: str | None
    seconds: float
    width: int
    height: int
    bytes: int
    model: str | None
    decisions: dict
    created_at: str


@dataclass(frozen=True, slots=True, kw_only=True)
class FinishedVideo:
    """What a finished job stores on its `running` row."""

    storage_key: str
    poster_key: str
    seconds: float
    width: int
    height: int
    bytes: int
    model: str
    decisions: dict = field(default_factory=dict)


def start_video(conn: sqlite3.Connection, owner_id: int, group_id: int, language: str,
                title: str) -> int:
    """Write the `running` row of a new attempt for this memory and language, and drop
    the film's earlier attempts that are not ready. Returns the new row id."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "DELETE FROM videos WHERE owner_id = ? AND group_id = ? AND language = ?"
            " AND status != 'ready'", (owner_id, group_id, language))
        video_id = conn.execute(
            "INSERT INTO videos(owner_id, group_id, language, title, generated, status,"
            f" created_at, updated_at) VALUES (?, ?, ?, ?, 1, 'running', {NOW_SQL}, {NOW_SQL})",
            (owner_id, group_id, language, title)).lastrowid
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return int(video_id)


def start_story_video(conn: sqlite3.Connection, owner_id: int, language: str,
                      title: str) -> int:
    """Write the `running` row of a new story video, one with no memory, and drop the
    owner's earlier story attempts that are not ready. Returns the new row id."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM videos WHERE owner_id = ? AND group_id IS NULL"
                     " AND status != 'ready'", (owner_id,))
        video_id = conn.execute(
            "INSERT INTO videos(owner_id, group_id, language, title, generated, status,"
            f" created_at, updated_at) VALUES (?, NULL, ?, ?, 1, 'running', {NOW_SQL},"
            f" {NOW_SQL})", (owner_id, language, title)).lastrowid
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return int(video_id)


def latest_story_attempt(conn: sqlite3.Connection, owner_id: int) -> Video | None:
    """The owner's newest story video row, of any status, or None."""
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM videos WHERE owner_id = ? AND group_id IS NULL"
        " ORDER BY id DESC LIMIT 1", (owner_id,)).fetchone()
    return None if row is None else _video(row)


def note_job(conn: sqlite3.Connection, video_id: int, job: str) -> None:
    """Record the video service's job id on a `running` attempt, so an app restart can
    cancel that job (§11.2)."""
    conn.execute(
        f"UPDATE videos SET decisions_json = ?, updated_at = {NOW_SQL}"
        " WHERE id = ? AND status = 'running'", (json.dumps({"job": job}), video_id))


def running_jobs(conn: sqlite3.Connection) -> list[str]:
    """The video service job of every attempt still `running`, in row order (§11.2): the
    jobs an app restart left behind."""
    jobs = []
    for row in conn.execute("SELECT decisions_json FROM videos WHERE status = 'running'"
                            " AND decisions_json IS NOT NULL ORDER BY id"):
        try:
            job = json.loads(row["decisions_json"]).get("job")
        except (ValueError, AttributeError):
            continue
        if isinstance(job, str) and job:
            jobs.append(job)
    return jobs


def finish_video(conn: sqlite3.Connection, store: Storage, video_id: int,
                 finished: FinishedVideo) -> None:
    """Mark the attempt ready, then delete the older ready video of the same memory and
    language with its files in `store`."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT owner_id, group_id, language FROM videos WHERE id = ?",
                           (video_id,)).fetchone()
        if row is None:
            raise LookupError(f"no video attempt {video_id}")
        conn.execute(
            "UPDATE videos SET status = 'ready', error = NULL, storage_key = ?, poster_key = ?,"
            f" seconds = ?, width = ?, height = ?, bytes = ?, model = ?, decisions_json = ?,"
            f" created_at = {NOW_SQL}, updated_at = {NOW_SQL} WHERE id = ?",
            (finished.storage_key, finished.poster_key, finished.seconds, finished.width,
             finished.height, finished.bytes, finished.model,
             json.dumps(finished.decisions, ensure_ascii=False), video_id))
        replaced = conn.execute(
            "SELECT id, storage_key, poster_key FROM videos WHERE owner_id = ? AND group_id = ?"
            " AND language = ? AND status = 'ready' AND id != ?",
            (row["owner_id"], row["group_id"], row["language"], video_id)).fetchall()
        conn.executemany("DELETE FROM videos WHERE id = ?", [(old["id"],) for old in replaced])
        # Keys are content-addressed: a remake with the same bytes has the same keys, so
        # a file another row still names is kept.
        orphaned = {
            key for old in replaced for key in (old["storage_key"], old["poster_key"])
            if key and conn.execute(
                "SELECT 1 FROM videos WHERE storage_key = ? OR poster_key = ? LIMIT 1",
                (key, key)).fetchone() is None
        }
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    for key in orphaned:
        try:
            if store.exists(key):
                store.delete(key)
        except OSError as error:
            logger.warning("cannot clean obsolete file %s after video %s: %s", key, video_id, error)


def fail_video(conn: sqlite3.Connection, video_id: int, error: str) -> None:
    """Mark the attempt failed with the reason; the older ready video stays."""
    conn.execute(
        f"UPDATE videos SET status = 'failed', error = ?, updated_at = {NOW_SQL} WHERE id = ?",
        (error, video_id))


def drop_attempt(conn: sqlite3.Connection, video_id: int) -> None:
    """Remove a cancelled attempt: Cancel leaves no trace of it."""
    conn.execute("DELETE FROM videos WHERE id = ? AND status != 'ready'", (video_id,))


def read_video(conn: sqlite3.Connection, owner_id: int, video_id: int) -> Video | None:
    """The owner's video of any status, or None (another owner's included)."""
    row = conn.execute(f"SELECT {_COLUMNS} FROM videos WHERE id = ? AND owner_id = ?",
                       (video_id, owner_id)).fetchone()
    return None if row is None else _video(row)


def list_ready_videos(conn: sqlite3.Connection, owner_id: int) -> list[Video]:
    """The owner's ready videos, newest first."""
    return [_video(row) for row in conn.execute(
        f"SELECT {_COLUMNS} FROM videos WHERE owner_id = ? AND status = 'ready'"
        " ORDER BY created_at DESC, id DESC", (owner_id,))]


def film_video(conn: sqlite3.Connection, owner_id: int, group_id: int,
               language: str) -> Video | None:
    """The ready video of this memory and language, or None."""
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM videos WHERE owner_id = ? AND group_id = ? AND language = ?"
        " AND status = 'ready' ORDER BY id DESC LIMIT 1",
        (owner_id, group_id, language)).fetchone()
    return None if row is None else _video(row)


def latest_attempt(conn: sqlite3.Connection, owner_id: int, group_id: int,
                   language: str) -> Video | None:
    """The newest row of this memory and language, of any status, or None. A `running`
    row with no live job is an interrupted attempt."""
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM videos WHERE owner_id = ? AND group_id = ? AND language = ?"
        " ORDER BY id DESC LIMIT 1", (owner_id, group_id, language)).fetchone()
    return None if row is None else _video(row)


def _video(row: sqlite3.Row) -> Video:
    return Video(
        id=int(row["id"]), owner_id=int(row["owner_id"]),
        group_id=None if row["group_id"] is None else int(row["group_id"]),
        language=row["language"], title=row["title"], generated=bool(row["generated"]),
        status=row["status"], error=row["error"], storage_key=row["storage_key"],
        poster_key=row["poster_key"], seconds=float(row["seconds"]), width=int(row["width"]),
        height=int(row["height"]), bytes=int(row["bytes"]), model=row["model"],
        decisions=json.loads(row["decisions_json"] or "{}"), created_at=row["created_at"])
