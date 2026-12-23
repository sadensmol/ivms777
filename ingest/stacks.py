"""Near-duplicate stacks (design §6.3): look-alike photos shot close in time, shown as one
library tile with a cover photo.

The stacks are derived: the stacking job replaces them on every run. The owner's
choices (`photos.stack_choice`: a chosen cover, a removed photo) live on the photo row,
so a run never loses them. The job's stage, progress and cancel flag live in
`stack_runs`, so the app can show and stop a run of the worker. Every query is scoped to
the owner.
"""

import hashlib
import json
import logging
import sqlite3
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

import numpy as np

from config import Settings
from embedding.store import read_vector_blobs
from embedding.vectors import from_blob
from i18n import UserMessage

logger = logging.getLogger(__name__)

STAGE_READING = "Reading photos"
STAGE_COMPARING = "Comparing photos"
STAGE_SAVING = "Saving stacks"
# A running row not updated for this long belongs to a dead run; the next pass takes over.
_STALE_RUN = timedelta(seconds=120)
_CHUNK_MAX = 200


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


class StackNotFound(StackError):
    """The photo is in no stack of the owner; the route answers 404."""


class _Cancelled(Exception):
    """The owner asked the running job to stop."""


class _Outdated(Exception):
    """The library changed while the run compared it."""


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


@dataclass(frozen=True, slots=True, kw_only=True)
class _Candidate:
    photo_id: int
    shot_at: datetime


def params_from(settings: Settings) -> StackParams:
    return StackParams(min_cosine=settings.stack_min_cosine,
                       max_gap_seconds=settings.stack_max_gap_seconds)


def find_stacks(photos: Iterable[StackPhoto], params: StackParams) -> list[list[int]]:
    """The groups of two or more look-alike photos; `photos` come in capture-time order.

    Single linkage over a sliding time window: each photo is compared with the earlier
    photos at most `max_gap_seconds` before it, so only that window is held in memory.
    """
    parent: dict[int, int] = {}
    order: list[int] = []

    def root(photo_id: int) -> int:
        while parent[photo_id] != photo_id:
            parent[photo_id] = parent[parent[photo_id]]
            photo_id = parent[photo_id]
        return photo_id

    window: deque[tuple[int, datetime, np.ndarray]] = deque()
    for photo in photos:
        vector = np.asarray(photo.vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            continue
        vector = vector / norm
        parent[photo.photo_id] = photo.photo_id
        order.append(photo.photo_id)
        while window and (photo.shot_at - window[0][1]).total_seconds() > params.max_gap_seconds:
            window.popleft()
        for other_id, _, other in window:
            if float(np.dot(vector, other)) >= params.min_cosine:
                parent[root(photo.photo_id)] = root(other_id)
        window.append((photo.photo_id, photo.shot_at, vector))

    groups: dict[int, list[int]] = {}
    for photo_id in order:
        groups.setdefault(root(photo_id), []).append(photo_id)
    return [group for group in groups.values() if len(group) >= 2]


def stacking_due(conn: sqlite3.Connection, owner_id: int, params: StackParams) -> bool:
    """Whether the job should run now: indexing is done, no run is going, and the owner
    asked for one or the library changed since the stored or the cancelled run."""
    if _embed_pending(conn, owner_id):
        return False
    row = _run_row(conn, owner_id)
    if row is None:
        return True
    if row["state"] == "running" and not _is_stale(row["updated_at"]):
        return False
    if row["requested_at"] is not None:
        return True
    fingerprint = _library_fingerprint(conn, owner_id)
    return (_signature(fingerprint, params) != row["signature"]
            and fingerprint != row["cancelled_signature"])


def run_stacking(conn: sqlite3.Connection, owner_id: int, params: StackParams) -> StackOutcome:
    """Find the owner's stacks and replace the stored ones in one transaction.

    SKIPPED when another fresh run holds the job, or when the library changed while it
    compared (a new run is then queued); CANCELLED, with nothing written, when the owner
    asked it to stop or cancelled this very library."""
    if not _claim(conn, owner_id):
        return StackOutcome.SKIPPED
    try:
        candidates = _candidates(conn, owner_id)
        ordered = sorted(candidates, key=lambda pair: (pair[0].shot_at, pair[0].photo_id))
        _progress(conn, owner_id, STAGE_COMPARING, 0, len(ordered))
        digests: dict[int, str] = {}
        try:
            groups = find_stacks(_stream(conn, owner_id, ordered, digests), params)
            _save(conn, owner_id, groups, _fingerprint(candidates, digests), params)
        except _Cancelled:
            _finish(conn, owner_id, "cancelled")
            logger.info("stacking for owner %s cancelled", owner_id)
            return StackOutcome.CANCELLED
        except _Outdated:
            _finish(conn, owner_id, "idle", rerun=True)
            logger.info("stacking for owner %s outdated by a library change; queued again",
                        owner_id)
            return StackOutcome.SKIPPED
    except BaseException:
        _finish(conn, owner_id, "idle")
        raise
    logger.info("stacking for owner %s: %d stack(s) of %d photo(s)",
                owner_id, len(groups), len(ordered))
    return StackOutcome.DONE


def request_run(conn: sqlite3.Connection, owner_id: int) -> None:
    """Queue a run ("Find stacks again") and forget an earlier cancel. A running job is
    cancelled, so the queued run starts on the next pass instead of being refused."""
    now = _now()
    _ensure_row(conn, owner_id)
    conn.execute(
        "UPDATE stack_runs SET requested_at = ?, cancelled_signature = NULL,"
        " cancel_requested_at = CASE WHEN state = 'running' THEN ? ELSE cancel_requested_at END"
        " WHERE owner_id = ?",
        (now, now, owner_id),
    )


def request_cancel(conn: sqlite3.Connection, owner_id: int) -> None:
    """Ask the running job to stop and drop a queued run. The library as it is now is
    remembered, so no run publishes stacks for it until it changes or the owner asks."""
    fingerprint = _library_fingerprint(conn, owner_id)
    _ensure_row(conn, owner_id)
    conn.execute(
        "UPDATE stack_runs SET cancel_requested_at = ?, requested_at = NULL,"
        " cancelled_signature = ?,"
        " state = CASE WHEN state <> 'running' AND requested_at IS NOT NULL"
        "   THEN 'cancelled' ELSE state END"
        " WHERE owner_id = ?",
        (_now(), fingerprint, owner_id),
    )


def job_status(conn: sqlite3.Connection, owner_id: int) -> StackJob:
    stacks = len(list_stacks(conn, owner_id))
    row = _run_row(conn, owner_id)
    if row is not None and row["state"] == "running" and not _is_stale(row["updated_at"]):
        total = row["total"]
        percent = min(100, row["done"] * 100 // total) if total else 0
        return StackJob(state=StackState.RUNNING, stage=row["stage"], percent=percent,
                        stacks=stacks)
    if row is not None and row["requested_at"] is not None:
        state = StackState.QUEUED
    elif _embed_pending(conn, owner_id):
        state = StackState.WAITING
    elif row is not None and row["state"] == "cancelled":
        state = StackState.CANCELLED
    else:
        state = StackState.IDLE
    return StackJob(state=state, stage=None, percent=0, stacks=stacks)


def stack_membership(conn: sqlite3.Connection, owner_id: int) -> dict[int, StackRef]:
    """Every stacked photo of the owner and its stack. A stack of one photo is no stack."""
    refs: dict[int, StackRef] = {}
    rows = conn.execute(
        "SELECT sp.photo_id, s.id AS stack_id, s.cover_photo_id,"
        " (SELECT count(*) FROM stack_photos c WHERE c.stack_id = s.id) AS size"
        " FROM stacks s JOIN stack_photos sp ON sp.stack_id = s.id WHERE s.owner_id = ?",
        (owner_id,),
    ).fetchall()
    for row in rows:
        if row["size"] < 2:
            continue
        refs[row["photo_id"]] = StackRef(stack_id=row["stack_id"], cover_id=row["cover_photo_id"],
                                         size=row["size"])
    return refs


def collapse_stacks(
    ordered_ids: Sequence[int], membership: Mapping[int, StackRef]
) -> list[Tile]:
    """One tile per stack, at the place of its first photo in `ordered_ids`: the cover
    when the cover is listed, else that first photo. Other photos keep their own tile."""
    listed = set(ordered_ids)
    seen: set[int] = set()
    tiles: list[Tile] = []
    for photo_id in ordered_ids:
        ref = membership.get(photo_id)
        if ref is None:
            tiles.append(Tile(photo_id=photo_id, stack=None))
            continue
        if ref.stack_id in seen:
            continue
        seen.add(ref.stack_id)
        shown = ref.cover_id if ref.cover_id in listed else photo_id
        tiles.append(Tile(photo_id=shown, stack=ref))
    return tiles


def list_stacks(conn: sqlite3.Connection, owner_id: int) -> list[Stack]:
    """The owner's stacks, newest cover first."""
    rows = conn.execute(
        "SELECT s.id FROM stacks s JOIN photos p ON p.id = s.cover_photo_id"
        " WHERE s.owner_id = ? ORDER BY p.shot_at IS NULL, p.shot_at DESC, s.id DESC",
        (owner_id,),
    ).fetchall()
    found = (get_stack(conn, owner_id, row["id"]) for row in rows)
    return [stack for stack in found if stack is not None]


def get_stack(conn: sqlite3.Connection, owner_id: int, stack_id: int) -> Stack | None:
    """One stack of the owner: its cover first, then its photos by capture time."""
    head = conn.execute(
        "SELECT s.cover_photo_id, p.stack_choice FROM stacks s"
        " JOIN photos p ON p.id = s.cover_photo_id WHERE s.id = ? AND s.owner_id = ?",
        (stack_id, owner_id),
    ).fetchone()
    if head is None:
        return None
    members = [
        row["id"] for row in conn.execute(
            "SELECT p.id FROM stack_photos sp JOIN photos p ON p.id = sp.photo_id"
            " WHERE sp.stack_id = ? ORDER BY p.shot_at IS NULL, p.shot_at, p.id",
            (stack_id,),
        )
    ]
    if len(members) < 2:
        return None
    cover_id = head["cover_photo_id"]
    others = tuple(photo_id for photo_id in members if photo_id != cover_id)
    return Stack(stack_id=stack_id, cover_id=cover_id, photo_ids=(cover_id, *others),
                 cover_chosen=head["stack_choice"] == "cover")


def choose_cover(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    """Make the photo the cover of its stack; the choice outlives every later run."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        stack = _stack_of(conn, owner_id, photo_id)
        conn.execute(
            "UPDATE photos SET stack_choice = NULL, stack_choice_at = NULL"
            " WHERE stack_choice = 'cover' AND id IN (SELECT value FROM json_each(?))",
            (json.dumps(stack.photo_ids),),
        )
        conn.execute(
            "UPDATE photos SET stack_choice = 'cover', stack_choice_at = ? WHERE id = ?",
            (_now(), photo_id),
        )
        conn.execute("UPDATE stacks SET cover_photo_id = ? WHERE id = ?",
                     (photo_id, stack.stack_id))
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def remove_from_stack(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    """Take the photo out of its stack; no later run puts it in a stack again. A stack
    left with one photo is deleted; a removed cover gets an automatic successor."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        stack = _stack_of(conn, owner_id, photo_id)
        conn.execute(
            "UPDATE photos SET stack_choice = 'removed', stack_choice_at = ? WHERE id = ?",
            (_now(), photo_id),
        )
        rest = [member for member in stack.photo_ids if member != photo_id]
        if len(rest) < 2:
            conn.execute("DELETE FROM stacks WHERE id = ?", (stack.stack_id,))
        else:
            conn.execute("DELETE FROM stack_photos WHERE stack_id = ? AND photo_id = ?",
                         (stack.stack_id, photo_id))
            if stack.cover_id == photo_id:
                conn.execute("UPDATE stacks SET cover_photo_id = ? WHERE id = ?",
                             (_pick_cover(conn, rest), stack.stack_id))
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def prune_small_stacks(conn: sqlite3.Connection, owner_id: int) -> None:
    """Delete the owner's stacks a photo delete left with fewer than two photos."""
    conn.execute(
        "DELETE FROM stacks WHERE owner_id = ?"
        " AND (SELECT count(*) FROM stack_photos sp WHERE sp.stack_id = stacks.id) < 2",
        (owner_id,),
    )


def stack_of_photo(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> Stack | None:
    """The owner's stack that holds the photo now, whatever id an older page knew it by."""
    row = conn.execute(
        "SELECT sp.stack_id FROM stack_photos sp JOIN stacks s ON s.id = sp.stack_id"
        " WHERE sp.photo_id = ? AND s.owner_id = ?",
        (photo_id, owner_id),
    ).fetchone()
    return get_stack(conn, owner_id, row["stack_id"]) if row is not None else None


def _stack_of(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> Stack:
    stack = stack_of_photo(conn, owner_id, photo_id)
    if stack is None:
        raise StackNotFound("This photo is in no stack.")
    return stack


def _pick_cover(conn: sqlite3.Connection, photo_ids: Sequence[int]) -> int:
    """The owner's latest chosen cover among the photos, else the sharpest, then the
    largest, then the earliest shot, then the lowest id."""
    rows = conn.execute(
        "SELECT p.id, p.stack_choice, p.stack_choice_at, p.shot_at,"
        " COALESCE(p.width * p.height, 0) AS pixels,"
        " COALESCE((SELECT max(pt.score) FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id"
        "   WHERE pt.photo_id = p.id AND t.dimension = 'quality' AND t.label = 'sharp'), 0)"
        " - COALESCE((SELECT max(pt.score) FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id"
        "   WHERE pt.photo_id = p.id AND t.dimension = 'quality' AND t.label = 'blurry'), 0)"
        " AS quality"
        " FROM photos p WHERE p.id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(photo_ids)),),
    ).fetchall()
    chosen = [row for row in rows if row["stack_choice"] == "cover"]
    if chosen:
        return max(chosen, key=lambda row: (row["stack_choice_at"] or "", -row["id"]))["id"]
    best = min(rows, key=lambda row: (-row["quality"], -row["pixels"],
                                      row["shot_at"] is None, row["shot_at"] or "", row["id"]))
    return int(best["id"])


def _candidates(conn: sqlite3.Connection, owner_id: int) -> list[tuple[_Candidate, str]]:
    """The owner's stackable photos, each with its vector model for the signature."""
    found: list[tuple[_Candidate, str]] = []
    for row in conn.execute(
        "SELECT id, shot_at, embedding_model FROM photos"
        " WHERE owner_id = ? AND embedding_model IS NOT NULL AND shot_at IS NOT NULL"
        " AND thumb_key IS NOT NULL AND duplicate_of IS NULL"
        " AND (stack_choice IS NULL OR stack_choice <> 'removed')"
        " ORDER BY id",
        (owner_id,),
    ):
        shot_at = _parse_time(row["shot_at"])
        if shot_at is not None:
            found.append((_Candidate(photo_id=row["id"], shot_at=shot_at),
                          row["embedding_model"]))
    return found


def _library_fingerprint(conn: sqlite3.Connection, owner_id: int) -> str:
    """The owner's stackable library as it is now, its image vectors read a chunk at a time."""
    candidates = _candidates(conn, owner_id)
    ids = [candidate.photo_id for candidate, _ in candidates]
    digests: dict[int, str] = {}
    for start in range(0, len(ids), _CHUNK_MAX):
        blobs = read_vector_blobs(conn, ids[start:start + _CHUNK_MAX])
        digests.update((photo_id, _digest(blob)) for photo_id, blob in blobs.items())
    return _fingerprint(candidates, digests)


def _fingerprint(candidates: list[tuple[_Candidate, str]], digests: Mapping[int, str]) -> str:
    payload = json.dumps([[c.photo_id, c.shot_at.isoformat(), model, digests.get(c.photo_id)]
                          for c, model in candidates])
    return hashlib.sha256(payload.encode()).hexdigest()


def _signature(fingerprint: str, params: StackParams) -> str:
    payload = json.dumps([params.min_cosine, params.max_gap_seconds, fingerprint])
    return hashlib.sha256(payload.encode()).hexdigest()


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _stream(
    conn: sqlite3.Connection, owner_id: int, ordered: list[tuple[_Candidate, str]],
    digests: dict[int, str],
) -> Iterator[StackPhoto]:
    """The photos with their vectors in capture-time order, read a chunk at a time; the
    digest of every vector read goes into `digests`. After each read it records the
    progress and stops when the owner asked to cancel."""
    total = len(ordered)
    chunk = max(1, min(_CHUNK_MAX, total // 100 or 1))
    for start in range(0, total, chunk):
        part = [candidate for candidate, _ in ordered[start:start + chunk]]
        blobs = read_vector_blobs(conn, [c.photo_id for c in part])
        if _cancel_requested(conn, owner_id):
            raise _Cancelled()
        for candidate in part:
            blob = blobs.get(candidate.photo_id)
            if blob is not None:
                digests[candidate.photo_id] = _digest(blob)
                yield StackPhoto(photo_id=candidate.photo_id, shot_at=candidate.shot_at,
                                 vector=from_blob(blob))
        _progress(conn, owner_id, STAGE_COMPARING, start + len(part), total)


def _save(conn: sqlite3.Connection, owner_id: int, groups: list[list[int]],
          fingerprint: str, params: StackParams) -> None:
    """Replace the stored stacks, unless the owner cancelled, cancelled this library, or
    the library no longer is the one `groups` were found in."""
    _progress(conn, owner_id, STAGE_SAVING, 0, len(groups))
    now = _now()
    conn.execute("BEGIN IMMEDIATE")
    try:
        if _cancel_requested(conn, owner_id):
            raise _Cancelled()
        if _library_fingerprint(conn, owner_id) != fingerprint:
            raise _Outdated()
        row = _run_row(conn, owner_id)
        if row is not None and row["cancelled_signature"] == fingerprint:
            raise _Cancelled()
        conn.execute("DELETE FROM stacks WHERE owner_id = ?", (owner_id,))
        for group in groups:
            stack_id = conn.execute(
                "INSERT INTO stacks(owner_id, cover_photo_id, created_at) VALUES (?, ?, ?)",
                (owner_id, _pick_cover(conn, group), now),
            ).lastrowid
            conn.executemany(
                "INSERT INTO stack_photos(stack_id, photo_id) VALUES (?, ?)",
                [(stack_id, photo_id) for photo_id in group],
            )
        conn.execute(
            "UPDATE stack_runs SET state = 'done', stage = NULL, done = total, signature = ?,"
            " cancelled_signature = NULL, cancel_requested_at = NULL, finished_at = ?,"
            " updated_at = ? WHERE owner_id = ?",
            (_signature(fingerprint, params), now, now, owner_id),
        )
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _claim(conn: sqlite3.Connection, owner_id: int) -> bool:
    now = datetime.now(UTC)
    _ensure_row(conn, owner_id)
    claimed = conn.execute(
        "UPDATE stack_runs SET state = 'running', stage = ?, done = 0, total = 0,"
        " requested_at = NULL, cancel_requested_at = NULL, started_at = ?, finished_at = NULL,"
        " updated_at = ? WHERE owner_id = ? AND (state <> 'running' OR updated_at < ?)",
        (STAGE_READING, now.isoformat(), now.isoformat(), owner_id,
         (now - _STALE_RUN).isoformat()),
    )
    return claimed.rowcount == 1


def _finish(conn: sqlite3.Connection, owner_id: int, state: str, *,
            rerun: bool = False) -> None:
    now = _now()
    conn.execute(
        "UPDATE stack_runs SET state = ?, stage = NULL, cancel_requested_at = NULL,"
        " requested_at = CASE WHEN ? THEN COALESCE(requested_at, ?) ELSE requested_at END,"
        " finished_at = ?, updated_at = ? WHERE owner_id = ?",
        (state, rerun, now, now, now, owner_id),
    )


def _progress(conn: sqlite3.Connection, owner_id: int, stage: str, done: int,
              total: int) -> None:
    conn.execute(
        "UPDATE stack_runs SET stage = ?, done = ?, total = ?, updated_at = ? WHERE owner_id = ?",
        (stage, done, total, _now(), owner_id),
    )


def _cancel_requested(conn: sqlite3.Connection, owner_id: int) -> bool:
    row = conn.execute(
        "SELECT cancel_requested_at FROM stack_runs WHERE owner_id = ?", (owner_id,)
    ).fetchone()
    return row is not None and row["cancel_requested_at"] is not None


def _ensure_row(conn: sqlite3.Connection, owner_id: int) -> None:
    conn.execute(
        "INSERT INTO stack_runs(owner_id, state, updated_at) VALUES (?, 'idle', ?)"
        " ON CONFLICT(owner_id) DO NOTHING",
        (owner_id, _now()),
    )


def _run_row(conn: sqlite3.Connection, owner_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM stack_runs WHERE owner_id = ?", (owner_id,)).fetchone()


def _embed_pending(conn: sqlite3.Connection, owner_id: int) -> bool:
    return conn.execute(
        "SELECT 1 FROM jobs j JOIN photos p ON p.id = j.photo_id"
        " WHERE p.owner_id = ? AND j.stage = 'embed' AND j.status IN ('pending', 'running')"
        " LIMIT 1",
        (owner_id,),
    ).fetchone() is not None


def _is_stale(updated_at: str) -> bool:
    return datetime.fromisoformat(updated_at) < datetime.now(UTC) - _STALE_RUN


def _parse_time(text: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _now() -> str:
    return datetime.now(UTC).isoformat()
