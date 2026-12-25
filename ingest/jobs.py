import sqlite3
from datetime import UTC, datetime

# `caption_embed` is the §9 caption-meaning vector. It is a real stage like the
# others — queued per photo, counted, reprocessable — but it is DRAINED IN ONE
# BATCH (pipeline group 2c) rather than photo by photo, because the text embedder
# loads once and embeds 50 captions in a single call.
# `video_prepare` (design §8) samples a clip's frames and makes its browser copy. It
# comes first because every later stage of a clip reads its sampled frames; a photo
# never gets it, and a clip never gets `faces`.
STAGES: tuple[str, ...] = (
    "video_prepare", "thumbnail", "embed", "taxonomy", "caption", "caption_embed", "faces",
)
VIDEO_STAGES: tuple[str, ...] = tuple(stage for stage in STAGES if stage != "faces")
IMAGE_STAGES: tuple[str, ...] = tuple(stage for stage in STAGES if stage != "video_prepare")
MAX_ATTEMPTS = 3
# What each later clip stage reads (design §8). A clip stage whose input stage failed
# for good can never run, so it fails too instead of waiting forever.
CLIP_STAGE_INPUTS: dict[str, tuple[str, ...]] = {
    "thumbnail": ("video_prepare",),
    "embed": ("video_prepare",),
    "taxonomy": ("embed", "thumbnail"),
    "caption": ("video_prepare",),
    "caption_embed": ("caption",),
}
# A cancelled job (design §8) stays out of every count here: it is not work left to do,
# and only an explicit reprocess makes it pending again.
STATUSES = ("pending", "running", "done", "failed")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def enqueue(conn: sqlite3.Connection, photo_id: int, stage: str) -> None:
    conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, updated_at) VALUES (?, ?, 'pending', ?)"
        " ON CONFLICT(photo_id, stage) DO NOTHING",
        (photo_id, stage, _now()),
    )


def claim_next(
    conn: sqlite3.Connection, stage: str, exclude: set[int] | None = None
) -> int | None:
    """Claim the lowest-id pending photo for `stage`.

    `exclude` skips photos already attempted in this pass. A failed job returns to
    'pending' while attempts remain, so without it a single failing photo would be
    re-claimed forever and starve the rest of the queue.
    """
    if exclude:
        placeholders = ", ".join("?" for _ in exclude)
        row = conn.execute(
            "SELECT photo_id FROM jobs WHERE stage = ? AND status = 'pending'"
            f" AND photo_id NOT IN ({placeholders}) ORDER BY photo_id LIMIT 1",
            (stage, *exclude),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT photo_id FROM jobs WHERE stage = ? AND status = 'pending'"
            " ORDER BY photo_id LIMIT 1",
            (stage,),
        ).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE jobs SET status = 'running', updated_at = ? WHERE photo_id = ? AND stage = ?",
        (_now(), row["photo_id"], stage),
    )
    return int(row["photo_id"])


def complete(conn: sqlite3.Connection, photo_id: int, stage: str) -> None:
    conn.execute(
        "UPDATE jobs SET status = 'done', error = NULL, progress = 1.0, updated_at = ?"
        " WHERE photo_id = ? AND stage = ? AND status != 'cancelled'",
        (_now(), photo_id, stage),
    )


def record_done_at(conn: sqlite3.Connection, photo_id: int, stage: str, when: str) -> None:
    """Mark a job done with a GIVEN timestamp — for work that happened before it was
    a stage, and is only now being written down.

    It matters because `stage_speed` reads `updated_at`: stamping a whole backfilled
    library with `now` puts hundreds of completions on one instant and the UI reports
    a fictional 6327/s. The photo's own caption time is when the work really happened.
    """
    enqueue(conn, photo_id, stage)
    conn.execute(
        "UPDATE jobs SET status = 'done', error = NULL, updated_at = ?"
        " WHERE photo_id = ? AND stage = ?",
        (when, photo_id, stage),
    )


def fail(conn: sqlite3.Connection, photo_id: int, stage: str, error: str) -> None:
    conn.execute(
        "UPDATE jobs SET attempts = attempts + 1,"
        " status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE 'pending' END,"
        " error = ?, updated_at = ? WHERE photo_id = ? AND stage = ? AND status != 'cancelled'",
        (MAX_ATTEMPTS, error, _now(), photo_id, stage),
    )


def fail_for_good(conn: sqlite3.Connection, photo_id: int, stage: str, error: str) -> None:
    """Fail one job at once, with no attempt left: a retry would only repeat the same
    long failure (a transcode that ran to its deadline, design §8)."""
    conn.execute(
        "UPDATE jobs SET attempts = attempts + 1, status = 'failed', error = ?, updated_at = ?"
        " WHERE photo_id = ? AND stage = ? AND status != 'cancelled'",
        (error, _now(), photo_id, stage),
    )


def runnable_count(conn: sqlite3.Connection, stage: str) -> int:
    """Pending jobs of `stage` that can run now: a clip's job counts only once the
    clip is prepared. A clip still waiting for `video_prepare` must not make a pass
    load models for work that would only wait again (design §8)."""
    return conn.execute(
        "SELECT count(*) FROM jobs j JOIN photos p ON p.id = j.photo_id"
        " WHERE j.stage = ? AND j.status = 'pending' AND (p.media_type != 'video'"
        "   OR EXISTS (SELECT 1 FROM jobs v WHERE v.photo_id = j.photo_id"
        "              AND v.stage = 'video_prepare' AND v.status = 'done'))",
        (stage,),
    ).fetchone()[0]


def fail_blocked_clip_stages(conn: sqlite3.Connection) -> int:
    """Fail every waiting clip stage whose input stage failed for good (design §8).

    A failed `video_prepare` leaves no frames, so the clip's later stages would wait
    forever: always pending, never resumable, and keeping the model stages busy for
    nothing. Failing them makes the clip stopped, so Resume is offered. Repeats until
    no stage changes, so a failure flows down the whole chain. Returns how many
    stages failed."""
    total = 0
    while True:
        changed = 0
        for stage, inputs in CLIP_STAGE_INPUTS.items():
            placeholders = ", ".join("?" for _ in inputs)
            changed += conn.execute(
                "UPDATE jobs SET status = 'failed', error = ?, updated_at = ?"
                " WHERE stage = ? AND status = 'pending' AND photo_id IN ("
                "   SELECT j.photo_id FROM jobs j JOIN photos p ON p.id = j.photo_id"
                f"  WHERE p.media_type = 'video' AND j.status = 'failed'"
                f"  AND j.stage IN ({placeholders}))",
                (f"{stage} needs {' and '.join(inputs)}, which failed", _now(), stage, *inputs),
            ).rowcount
        total += changed
        if changed == 0:
            return total


def reprocess(
    conn: sqlite3.Connection, owner_id: int, from_stage: str, to_stage: str | None = None
) -> int:
    """Reset a range of stages to 'pending' for the owner's photos.

    Resets `from_stage` through `to_stage` inclusive (default: through the last
    stage). Downstream stages in the range are reset too because their output
    depends on the one being rerun (re-embedding changes the vectors the taxonomy
    reads). Bounding with `to_stage` lets the UI re-run the cheap stages
    (thumbnails → tags) without re-running the slow, unnecessary captioning of
    already-captioned photos (images are static). Handlers are idempotent, so the
    worker re-runs them on its next drain. Returns the number of photos queued.
    """
    photo_ids = [
        row["id"] for row in conn.execute(
            "SELECT id FROM photos WHERE owner_id = ?", (owner_id,)
        )
    ]
    return _requeue(conn, photo_ids, from_stage, to_stage)


def reprocess_library(
    conn: sqlite3.Connection, from_stage: str, to_stage: str | None = None
) -> int:
    """`reprocess` for the photos of EVERY account — after a model switch, because the
    models and the search index they fill are app-wide (§4.1)."""
    photo_ids = [row["id"] for row in conn.execute("SELECT id FROM photos")]
    return _requeue(conn, photo_ids, from_stage, to_stage)


def stages_for(media_type: str) -> tuple[str, ...]:
    return VIDEO_STAGES if media_type == "video" else IMAGE_STAGES


def _requeue(
    conn: sqlite3.Connection, photo_ids: list[int], from_stage: str, to_stage: str | None
) -> int:
    if from_stage not in STAGES:
        raise ValueError(f"unknown stage: {from_stage}")
    end = STAGES.index(to_stage) + 1 if to_stage in STAGES else len(STAGES)
    stages = STAGES[STAGES.index(from_stage):end]
    by_media: dict[str, list[int]] = {}
    for photo_id, media_type in _media_types(conn, photo_ids).items():
        by_media.setdefault(media_type, []).append(photo_id)
    for media_type, ids in by_media.items():
        applicable = [stage for stage in stages if stage in stages_for(media_type)]
        for photo_id in ids:
            for stage in applicable:
                enqueue(conn, photo_id, stage)  # create a job row where one is missing
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            placeholders = ", ".join("?" for _ in chunk)
            for stage in applicable:
                # A reprocess is the explicit retry that also resumes cancelled work (§8).
                conn.execute(
                    "UPDATE jobs SET status = 'pending', attempts = 0, error = NULL,"
                    " progress = 0, cancel_requested = 0, updated_at = ?"
                    f" WHERE stage = ? AND photo_id IN ({placeholders})",
                    (_now(), stage, *chunk),
                )
    return len(photo_ids)


def _media_types(conn: sqlite3.Connection, photo_ids: list[int]) -> dict[int, str]:
    found: dict[int, str] = {}
    for start in range(0, len(photo_ids), 500):
        chunk = photo_ids[start:start + 500]
        placeholders = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"SELECT id, media_type FROM photos WHERE id IN ({placeholders})", chunk
        ):
            found[int(row["id"])] = row["media_type"]
    return found


def cancel_unfinished(conn: sqlite3.Connection, photo_id: int) -> int:
    """Cancel every pending or running stage of one item (design §8). A running stage
    sees the request and stops; no backfill restarts a cancelled stage. Returns how
    many stages were cancelled; a repeated cancel finds none and changes nothing."""
    cursor = conn.execute(
        "UPDATE jobs SET status = 'cancelled', cancel_requested = 1, updated_at = ?"
        " WHERE photo_id = ? AND status IN ('pending', 'running')",
        (_now(), photo_id),
    )
    return cursor.rowcount


def resume_clip(conn: sqlite3.Connection, photo_id: int) -> None:
    """Start one clip's processing again after a cancel or a failure (design §8): its
    preparation and every later clip stage become pending with no attempts, because
    each later stage reads the frames that preparation makes."""
    _requeue(conn, [photo_id], VIDEO_STAGES[0], None)


def cancel_requested(conn: sqlite3.Connection, photo_id: int, stage: str) -> bool:
    row = conn.execute(
        "SELECT cancel_requested FROM jobs WHERE photo_id = ? AND stage = ?", (photo_id, stage)
    ).fetchone()
    return row is None or bool(row["cancel_requested"])


def record_progress(
    conn: sqlite3.Connection, photo_id: int, stage: str, fraction: float
) -> None:
    conn.execute(
        "UPDATE jobs SET progress = ? WHERE photo_id = ? AND stage = ? AND status = 'running'",
        (max(0.0, min(1.0, fraction)), photo_id, stage),
    )


def reprocess_one(conn: sqlite3.Connection, photo_id: int, stage: str) -> None:
    """Reset one photo's one stage to 'pending' so the worker re-runs just it.

    For the per-photo re-tag / re-caption on `/photo` — the model-derived stages
    change (new vocab, new caption model) while thumbnails/embeddings are static.
    Idempotent; creates the job row if the photo predates the stage.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage}")
    enqueue(conn, photo_id, stage)
    conn.execute(
        "UPDATE jobs SET status = 'pending', attempts = 0, error = NULL, progress = 0,"
        " cancel_requested = 0, updated_at = ? WHERE photo_id = ? AND stage = ?",
        (_now(), photo_id, stage),
    )


def requeue_running(conn: sqlite3.Connection, photo_id: int, stage: str) -> None:
    """Return one in-flight job to 'pending' WITHOUT counting an attempt — for a
    caption aborted mid-flight by an interactive preempt (§8.1). The photo was
    claimed ('running'); the abort is not a failure, so it re-runs on the next pass
    instead of being stranded 'running' until a worker restart."""
    conn.execute(
        "UPDATE jobs SET status = 'pending', updated_at = ? WHERE photo_id = ? AND stage = ?",
        (_now(), photo_id, stage),
    )


def defer(conn: sqlite3.Connection, photo_id: int, stage: str, error: str) -> None:
    """Return one claimed job to 'pending' WITHOUT counting an attempt, and record why —
    for a stage whose service is down (§8): an outage is not the photo's fault, so it
    must never use up the photo's attempts."""
    conn.execute(
        "UPDATE jobs SET status = 'pending', error = ?, updated_at = ?"
        " WHERE photo_id = ? AND stage = ?",
        (error, _now(), photo_id, stage),
    )


def requeue_stalled(conn: sqlite3.Connection) -> int:
    """Return every 'running' job to 'pending' — call once at worker startup.

    A job is 'running' only while a worker holds it; a killed or restarted worker
    (a crash, or `watchfiles` reloading it on a code change) leaves its in-flight
    jobs stranded in 'running', and `claim_next` only picks 'pending', so they
    would never run again. At startup no job is legitimately running yet, so any
    'running' row is an orphan to reclaim — this is what makes §8's "resume exactly
    where it stopped" true across restarts. Single-owner (§3.2), so there is no
    live worker whose job this could steal. Returns how many were requeued.
    """
    cur = conn.execute(
        "UPDATE jobs SET status = 'pending', updated_at = ? WHERE status = 'running'",
        (_now(),),
    )
    return cur.rowcount


def format_speed(per_sec: float | None) -> str | None:
    """Human-readable throughput label (§13), ALWAYS per second — never per minute
    or hour. A slow stage like captioning (~30 s each) keeps extra decimals so it
    still reads a real rate (e.g. `0.033/s`) instead of rounding to `0.0/s`."""
    if not per_sec:
        return None
    if per_sec >= 1.0:
        return f"{per_sec:.1f}/s"
    if per_sec >= 0.1:
        return f"{per_sec:.2f}/s"
    return f"{per_sec:.3f}/s"


def stage_speed(conn: sqlite3.Connection, stage: str, window: int = 50) -> float | None:
    """Recent throughput for a stage — completed jobs per second (§13).

    Measured over the most recent `window` completions from `jobs.updated_at`
    (set by `complete`). Because that history lives in the database, the last
    processing speed **survives a restart**: a freshly-started process reads the
    same rows and reports the last session's rate with no in-memory state. Returns
    None until there are two timed completions to measure a span across, or when
    all of them share one instant (a fully-batched stage in under a second).
    """
    rows = conn.execute(
        "SELECT updated_at FROM jobs WHERE stage = ? AND status = 'done'"
        " AND updated_at IS NOT NULL ORDER BY updated_at DESC LIMIT ?",
        (stage, window),
    ).fetchall()
    if len(rows) < 2:
        return None
    newest = datetime.fromisoformat(rows[0]["updated_at"])
    oldest = datetime.fromisoformat(rows[-1]["updated_at"])
    span = (newest - oldest).total_seconds()
    if span <= 0:
        return None
    return (len(rows) - 1) / span  # N completions span N-1 intervals over `span`


def stage_counts(conn: sqlite3.Connection, stage: str) -> dict[str, int]:
    counts = dict.fromkeys(STATUSES, 0)
    for row in conn.execute(
        "SELECT status, count(*) AS n FROM jobs WHERE stage = ? GROUP BY status", (stage,)
    ):
        counts[row["status"]] = row["n"]
    return counts


def owner_stage_counts(conn: sqlite3.Connection, owner_id: int, stage: str) -> dict[str, int]:
    """`stage_counts` over one account's photos only (§3.2): the upload page shows an
    account its own work, never the device's."""
    counts = dict.fromkeys(STATUSES, 0)
    for row in conn.execute(
        "SELECT j.status, count(*) AS n FROM jobs j JOIN photos p ON p.id = j.photo_id"
        " WHERE j.stage = ? AND p.owner_id = ? GROUP BY j.status",
        (stage, owner_id),
    ):
        counts[row["status"]] = row["n"]
    return counts


def owner_stage_speed(
    conn: sqlite3.Connection, owner_id: int, stage: str, window: int = 50
) -> float | None:
    """`stage_speed` over one account's photos only (§3.2)."""
    rows = conn.execute(
        "SELECT j.updated_at FROM jobs j JOIN photos p ON p.id = j.photo_id"
        " WHERE j.stage = ? AND j.status = 'done' AND j.updated_at IS NOT NULL"
        " AND p.owner_id = ? ORDER BY j.updated_at DESC LIMIT ?",
        (stage, owner_id, window),
    ).fetchall()
    if len(rows) < 2:
        return None
    newest = datetime.fromisoformat(rows[0]["updated_at"])
    oldest = datetime.fromisoformat(rows[-1]["updated_at"])
    span = (newest - oldest).total_seconds()
    if span <= 0:
        return None
    return (len(rows) - 1) / span
