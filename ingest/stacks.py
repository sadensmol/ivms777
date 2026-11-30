"""Near-duplicate stacks (design §6.3): look-alike photos shot close in time, shown as one
library tile with a cover photo.

The stacks are derived: the stacking job replaces them on every run. The owner's
choices (`photos.stack_choice`: a chosen cover, a removed photo) live on the photo row,
so a run never loses them. The job's stage, progress and cancel flag live in
`stack_runs`, so the app can show and stop a run of the worker. Every query is scoped to
the owner.
"""

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from config import Settings
from i18n import UserMessage


class StackState(StrEnum):
    IDLE = "idle"
    QUEUED = "queued"
    WAITING = "waiting"
    RUNNING = "running"
    CANCELLED = "cancelled"


class StackOutcome(StrEnum):
    DONE = "done"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class StackError(UserMessage):
    """A refusal shown to the user, in the UI language (design §13.2)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StackParams:
    min_cosine: float
    max_gap_seconds: float


@dataclass(frozen=True, slots=True, kw_only=True)
class StackPhoto:
    photo_id: int
    shot_at: datetime
    vector: Sequence[float]


@dataclass(frozen=True, slots=True, kw_only=True)
class StackRef:
    stack_id: int
    cover_id: int
    size: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Tile:
    photo_id: int
    stack: StackRef | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Stack:
    stack_id: int
    cover_id: int
    photo_ids: tuple[int, ...]
    cover_chosen: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class StackJob:
    state: StackState
    stage: str | None
    percent: int
    stacks: int


def params_from(settings: Settings) -> StackParams:
    return StackParams(min_cosine=1.0, max_gap_seconds=0.0)


def find_stacks(photos: Iterable[StackPhoto], params: StackParams) -> list[list[int]]:
    """The groups of two or more look-alike photos; `photos` come in capture-time order."""
    return []


def stacking_due(conn: sqlite3.Connection, owner_id: int, params: StackParams) -> bool:
    return False


def run_stacking(conn: sqlite3.Connection, owner_id: int, params: StackParams) -> StackOutcome:
    return StackOutcome.SKIPPED


def request_run(conn: sqlite3.Connection, owner_id: int) -> None:
    return None


def request_cancel(conn: sqlite3.Connection, owner_id: int) -> None:
    return None


def job_status(conn: sqlite3.Connection, owner_id: int) -> StackJob:
    return StackJob(state=StackState.IDLE, stage=None, percent=0, stacks=0)


def stack_membership(conn: sqlite3.Connection, owner_id: int) -> dict[int, StackRef]:
    return {}


def collapse_stacks(
    ordered_ids: Sequence[int], membership: Mapping[int, StackRef]
) -> list[Tile]:
    return []


def list_stacks(conn: sqlite3.Connection, owner_id: int) -> list[Stack]:
    return []


def get_stack(conn: sqlite3.Connection, owner_id: int, stack_id: int) -> Stack | None:
    return None


def choose_cover(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    return None


def remove_from_stack(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    return None
