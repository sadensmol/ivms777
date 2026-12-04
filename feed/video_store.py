"""Generated videos in the library (design §6, §11.2).

A video is a library item the app MADE from a memory's film. It lives in its own
`videos` table, never in `photos`, so no ingest stage, search, organizer, memory build or
stage-2 plan can read it. One memory and language keeps at most one ready video: a new
one replaces it only once it is finished.

No models, no HTTP: this module is a thin client (CLAUDE.md § "One model process").
"""

import sqlite3
from dataclasses import dataclass, field

from storage.base import Storage


@dataclass(frozen=True, slots=True, kw_only=True)
class Video:
    id: int
    owner_id: int
    group_id: int          # the memory it was made from; that memory may be gone since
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
    return 0


def finish_video(conn: sqlite3.Connection, store: Storage, video_id: int,
                 finished: FinishedVideo) -> None:
    """Mark the attempt ready, then delete the older ready video of the same memory and
    language with its files in `store`."""


def fail_video(conn: sqlite3.Connection, video_id: int, error: str) -> None:
    """Mark the attempt failed with the reason; the older ready video stays."""


def read_video(conn: sqlite3.Connection, owner_id: int, video_id: int) -> Video | None:
    """The owner's video of any status, or None (another owner's included)."""
    return None


def list_ready_videos(conn: sqlite3.Connection, owner_id: int) -> list[Video]:
    """The owner's ready videos, newest first."""
    return []


def film_video(conn: sqlite3.Connection, owner_id: int, group_id: int,
               language: str) -> Video | None:
    """The ready video of this memory and language, or None."""
    return None


def latest_attempt(conn: sqlite3.Connection, owner_id: int, group_id: int,
                   language: str) -> Video | None:
    """The newest row of this memory and language, of any status, or None. A `running`
    row with no live job is an interrupted attempt."""
    return None
