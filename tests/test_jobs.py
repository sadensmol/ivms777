import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient

from embedding.fakes import FakeEmbedder
from ingest import video
from ingest.jobs import (
    MAX_ATTEMPTS,
    claim_next,
    complete,
    enqueue,
    fail,
    format_speed,
    reprocess,
    requeue_stalled,
    stage_counts,
    stage_speed,
)
from ingest.worker import drain
from storage.local import LocalStorage
from tests.factories import add_photo, receive_clip
from tests.fixtures import make_clip, process_library
from tests.pages import Page
from web.app import create_app


def test_requeue_stalled_recovers_orphaned_running_jobs(conn):
    # A job left 'running' by a killed/restarted worker (claim_next set it running,
    # complete never came) must return to 'pending' so a fresh worker re-runs it —
    # otherwise claim_next (which only picks 'pending') strands it forever (§8).
    add_photo(conn, photo_id=1, content_hash="a", thumb_key="1.jpg")
    enqueue(conn, 1, "caption")
    claim_next(conn, "caption")
    assert stage_counts(conn, "caption")["running"] == 1
    assert requeue_stalled(conn) == 1
    assert stage_counts(conn, "caption")["running"] == 0
    assert stage_counts(conn, "caption")["pending"] == 1


def test_format_speed_is_always_per_second_never_minutes_or_hours():
    assert format_speed(None) is None
    assert format_speed(2.0) == "2.0/s"           # fast stages: per second
    assert format_speed(0.42) == "0.42/s"         # sub-1/s keeps 2 decimals
    assert format_speed(0.0333333) == "0.033/s"   # ~30 s/caption: per SECOND, never "/min"


def _done_at(conn, photo_id, stage, when):
    add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg")
    conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, updated_at) VALUES (?, ?, 'done', ?)",
        (photo_id, stage, when.isoformat()),
    )


def test_stage_speed_measures_recent_throughput(conn):
    # 5 captions finished 2s apart -> 4 intervals over 8s -> 0.5/s.
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(5):
        _done_at(conn, i + 1, "caption", base + timedelta(seconds=2 * i))
    assert abs(stage_speed(conn, "caption") - 0.5) < 1e-9


def test_stage_speed_none_without_two_completions(conn):
    assert stage_speed(conn, "caption") is None
    _done_at(conn, 1, "caption", datetime(2026, 1, 1, tzinfo=UTC))
    assert stage_speed(conn, "caption") is None  # one completion can't span a rate


def test_stage_speed_survives_restart_via_persisted_job_history(conn):
    # The rate is read from jobs.updated_at, which persists — no in-memory state,
    # so a fresh process (this fresh conn) still reports the last speed.
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(3):
        _done_at(conn, i + 1, "embed", base + timedelta(seconds=i))  # 2 intervals / 2s = 1/s
    assert abs(stage_speed(conn, "embed") - 1.0) < 1e-9


def test_reprocess_resets_the_stage_and_everything_downstream(conn):
    add_photo(conn, photo_id=1, content_hash="a", thumb_key="1.jpg")
    for stage in ("embed", "taxonomy"):
        enqueue(conn, 1, stage)
        complete(conn, 1, stage)
    assert reprocess(conn, owner_id=1, from_stage="embed") == 1
    assert stage_counts(conn, "embed")["pending"] == 1
    assert stage_counts(conn, "taxonomy")["pending"] == 1  # downstream reset too


def test_reprocess_range_stops_at_to_stage(conn):
    add_photo(conn, photo_id=1, content_hash="a", thumb_key="1.jpg")
    for stage in ("thumbnail", "embed", "taxonomy", "caption"):
        enqueue(conn, 1, stage)
        complete(conn, 1, stage)
    reprocess(conn, owner_id=1, from_stage="thumbnail", to_stage="taxonomy")
    for stage in ("thumbnail", "embed", "taxonomy"):
        assert stage_counts(conn, stage)["pending"] == 1
    assert stage_counts(conn, "caption")["done"] == 1   # caption left alone


def test_reprocess_taxonomy_leaves_embed_alone(conn):
    add_photo(conn, photo_id=1, content_hash="a", thumb_key="1.jpg")
    enqueue(conn, 1, "embed")
    complete(conn, 1, "embed")
    reprocess(conn, owner_id=1, from_stage="taxonomy")
    assert stage_counts(conn, "embed")["done"] == 1        # upstream untouched
    assert stage_counts(conn, "taxonomy")["pending"] == 1  # created and pending


def test_reprocess_is_owner_scoped(conn):
    add_photo(conn, photo_id=1, owner_id=1, content_hash="a", thumb_key="1.jpg")
    add_photo(conn, photo_id=2, owner_id=2, content_hash="b", thumb_key="2.jpg")
    enqueue(conn, 2, "taxonomy")
    complete(conn, 2, "taxonomy")
    reprocess(conn, owner_id=1, from_stage="taxonomy")
    counts = stage_counts(conn, "taxonomy")
    assert counts["done"] == 1     # owner 2 untouched
    assert counts["pending"] == 1  # owner 1's reset job


def insert_photo(conn, digest="h1"):
    return add_photo(conn, content_hash=digest)


def test_claim_returns_pending_photo_and_marks_it_running(conn):
    photo_id = insert_photo(conn)
    enqueue(conn, photo_id, "thumbnail")

    assert claim_next(conn, "thumbnail") == photo_id
    status = conn.execute(
        "SELECT status FROM jobs WHERE photo_id=? AND stage='thumbnail'", (photo_id,)
    ).fetchone()["status"]
    assert status == "running"


def test_claim_returns_none_when_nothing_pending(conn):
    assert claim_next(conn, "thumbnail") is None


def test_claimed_job_is_not_returned_twice(conn):
    photo_id = insert_photo(conn)
    enqueue(conn, photo_id, "thumbnail")
    claim_next(conn, "thumbnail")
    assert claim_next(conn, "thumbnail") is None


def test_complete_marks_done(conn):
    photo_id = insert_photo(conn)
    enqueue(conn, photo_id, "thumbnail")
    claim_next(conn, "thumbnail")
    complete(conn, photo_id, "thumbnail")
    assert stage_counts(conn, "thumbnail")["done"] == 1


def test_failure_retries_then_sticks_at_failed(conn):
    photo_id = insert_photo(conn)
    enqueue(conn, photo_id, "thumbnail")

    for _ in range(MAX_ATTEMPTS):
        assert claim_next(conn, "thumbnail") == photo_id
        fail(conn, photo_id, "thumbnail", "boom")

    assert claim_next(conn, "thumbnail") is None
    counts = stage_counts(conn, "thumbnail")
    assert counts["failed"] == 1
    row = conn.execute(
        "SELECT attempts, error FROM jobs WHERE photo_id=? AND stage='thumbnail'", (photo_id,)
    ).fetchone()
    assert row["attempts"] == MAX_ATTEMPTS
    assert row["error"] == "boom"


def test_enqueue_is_idempotent(conn):
    photo_id = insert_photo(conn)
    enqueue(conn, photo_id, "thumbnail")
    enqueue(conn, photo_id, "thumbnail")
    assert stage_counts(conn, "thumbnail")["pending"] == 1


def test_stage_counts_reports_every_status_key(conn):
    counts = stage_counts(conn, "caption")
    assert counts == {"pending": 0, "running": 0, "done": 0, "failed": 0}


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _received_clip(client, tmp_path):
    ctx = client.app.state.context
    clip = make_clip(tmp_path / "src" / "long.mp4", ("red", "green", "blue"), 7.0)
    result = receive_clip(ctx.conn, ctx.originals, clip, rel_path="Trip/long.mp4")
    assert result.created is True
    return ctx, result.photo_id, clip.read_bytes()


def _clip_jobs(ctx, photo_id):
    return {row["stage"]: row["status"] for row in ctx.conn.execute(
        "SELECT stage, status FROM jobs WHERE photo_id = ?", (photo_id,)
    )}


def _original(ctx, photo_id):
    key = ctx.conn.execute(
        "SELECT storage_key FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["storage_key"]
    return ctx.originals.read(key)


def test_cancelling_a_clip_stops_its_unfinished_work_and_keeps_the_original(
    client, color_models, tmp_path
):
    ctx, photo_id, original = _received_clip(client, tmp_path)

    response = client.post(f"/photo/{photo_id}/processing/cancel", follow_redirects=False)
    process_library(ctx)

    assert response.status_code == 303
    assert response.headers["location"] == "/upload"
    jobs = _clip_jobs(ctx, photo_id)
    assert jobs
    assert set(jobs.values()) == {"cancelled"}
    assert _original(ctx, photo_id) == original


def test_a_cancelled_clip_resumes_and_finishes_every_stage(client, color_models, tmp_path):
    # rv1-b2: after a cancel only the account-wide single-stage reprocess existed, and
    # the clip's later stages stayed cancelled with no thumbnail.
    ctx, photo_id, original = _received_clip(client, tmp_path)
    client.post(f"/photo/{photo_id}/processing/cancel", follow_redirects=False)
    process_library(ctx)

    response = client.post(f"/photo/{photo_id}/processing/resume", follow_redirects=False)
    process_library(ctx)

    assert response.status_code == 303
    assert response.headers["location"] == "/upload"
    jobs = _clip_jobs(ctx, photo_id)
    assert jobs
    assert set(jobs.values()) == {"done"}
    row = ctx.conn.execute(
        "SELECT thumb_key, playback_key FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()
    assert row["thumb_key"] is not None
    assert row["playback_key"] is not None
    assert _original(ctx, photo_id) == original


def test_a_clip_whose_preparation_timed_out_stops_shows_resume_and_resumes(
    client, color_models, monkeypatch, tmp_path
):
    # rv2-b6: after a failed preparation the later clip stages deferred forever, so the
    # clip never showed Resume and every pass embedded the whole vocabulary again.
    from tests.test_ingest_video import STALL_S, STALLING_FFMPEG

    ctx = client.app.state.context
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("red",), 2.0)
    photo_id = receive_clip(ctx.conn, ctx.originals, clip, rel_path="Trip/clip.mp4").photo_id
    fake = tmp_path / "stalling-ffmpeg"
    fake.write_text(f"#!{sys.executable}\n{STALLING_FFMPEG.format(stall=STALL_S)}")
    fake.chmod(0o755)
    monkeypatch.setenv("REAL_FFMPEG", imageio_ffmpeg.get_ffmpeg_exe())
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(fake))
    monkeypatch.setattr(video, "TRANSCODE_MIN_TIMEOUT_S", 1)
    monkeypatch.setattr(video, "TRANSCODE_SECONDS_PER_CLIP_SECOND", 1)
    process_library(ctx)

    statuses = ctx.conn.execute(
        "SELECT stage, status FROM jobs WHERE photo_id = ? AND status IN ('pending', 'running')",
        (photo_id,),
    ).fetchall()
    assert [tuple(row) for row in statuses] == []
    assert _clip_jobs(ctx, photo_id)["video_prepare"] == "failed"
    resume = f"/photo/{photo_id}/processing/resume"
    cancel = f"/photo/{photo_id}/processing/cancel"
    for page in ("/upload/progress", f"/photo/{photo_id}"):
        targets = Page(client.get(page).text).targets()
        assert resume in targets, page
        assert cancel not in targets, page

    text_calls = []
    embed_texts = FakeEmbedder.embed_texts

    def counting(self, texts):
        text_calls.append(len(texts))
        return embed_texts(self, texts)

    monkeypatch.setattr(FakeEmbedder, "embed_texts", counting)
    process_library(ctx)
    assert text_calls == []

    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE")
    response = client.post(resume, follow_redirects=False)
    process_library(ctx)

    assert response.status_code == 303
    assert set(_clip_jobs(ctx, photo_id).values()) == {"done"}
    assert ctx.conn.execute(
        "SELECT playback_key FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["playback_key"] is not None


def test_a_repeated_cancel_is_harmless_and_the_work_stays_cancelled(
    client, color_models, tmp_path
):
    ctx, photo_id, original = _received_clip(client, tmp_path)

    first = client.post(f"/photo/{photo_id}/processing/cancel", follow_redirects=False)
    process_library(ctx)
    again = client.post(f"/photo/{photo_id}/processing/cancel", follow_redirects=False)
    process_library(ctx)

    assert (first.status_code, again.status_code) == (303, 303)
    assert set(_clip_jobs(ctx, photo_id).values()) == {"cancelled"}
    assert _original(ctx, photo_id) == original


class _CancelOnPublish(LocalStorage):
    def __init__(self, root: Path, key: str, cancel) -> None:
        super().__init__(root)
        self.key = key
        self.cancel = cancel

    def write_file(self, key: str, source: Path) -> None:
        super().write_file(key, source)
        if key == self.key:
            self.cancel()


def test_a_cancel_that_arrives_after_preparation_finished_records_nothing(
    client, tmp_path
):
    ctx, photo_id, original = _received_clip(client, tmp_path)
    content_hash = ctx.conn.execute(
        "SELECT content_hash FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["content_hash"]
    derived = _CancelOnPublish(
        ctx.derived.root, video.playback_key(content_hash),
        lambda: client.post(f"/photo/{photo_id}/processing/cancel", follow_redirects=False),
    )

    drain(ctx.conn, {"video_prepare": video.video_prepare_handler(ctx.originals, derived, 320)},
          ("video_prepare",))

    row = ctx.conn.execute(
        "SELECT playback_key FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()
    assert row["playback_key"] is None
    assert ctx.conn.execute(
        "SELECT count(*) FROM video_frames WHERE photo_id = ?", (photo_id,)
    ).fetchone()[0] == 0
    assert _clip_jobs(ctx, photo_id)["video_prepare"] == "cancelled"
    assert _original(ctx, photo_id) == original
