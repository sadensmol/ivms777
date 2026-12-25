"""TECH-85 and TECH-186 regression tests found in QA verify (design §11.2)."""

import httpx
from fastapi.testclient import TestClient

from feed.build import Cancelled
from feed.video import build_video
from feed.video_store import film_video
from tests.test_video_build_qa import (
    JOB,
    LANGUAGE,
    OWNER,
    PLANNER,
    TITLE,
    FakeVideoModels,
    _build,
    _previous_video_kept,
    _status_error,
    insert_attempt,
    insert_ready_video,
    job_status,
    make_ready_film,
    stores_at,
)
from tests.test_web_video_qa import EVENT_WAIT_S, OTHER_JOB, QUICK_SHOTS, _app, _stores, _wait_until


def test_a_remake_with_the_same_bytes_keeps_the_new_video_files(conn, tmp_path):
    # The fake answers the same clips for the same film, so both runs write the same
    # content-addressed keys; replacing the old video must not delete them.
    stores = stores_at(tmp_path / "data")
    film = make_ready_film(conn, stores, seconds=(1.0, 1.0))
    first = build_video(conn, FakeVideoModels(), stores, OWNER, film.group_id,
                        language=LANGUAGE, planner_model=PLANNER, workdir=tmp_path / "w1")

    second = build_video(conn, FakeVideoModels(), stores, OWNER, film.group_id,
                         language=LANGUAGE, planner_model=PLANNER, workdir=tmp_path / "w2")

    current = film_video(conn, OWNER, film.group_id, LANGUAGE)
    assert current is not None and current.id == second != first
    assert stores.videos.exists(current.storage_key)
    assert stores.videos.exists(current.poster_key)
    assert stores.videos.read(current.storage_key)[4:8] == b"ftyp"
    assert conn.execute("SELECT count(*) FROM videos WHERE status = 'ready'").fetchone()[0] == 1


def test_a_cancel_whose_film_job_cancel_fails_still_drops_the_attempt(conn, tmp_path):
    # A failed cancel call must not turn the user's Cancel into a stored failure.
    class CancelFails(FakeVideoModels):
        def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
            super().cancel_film(job, timeout=timeout)
            raise _status_error(502, "QA-CANCEL-DOWN")

    stores = stores_at(tmp_path / "data")
    film = make_ready_film(conn, stores)
    previous = insert_ready_video(conn, stores.videos, owner_id=OWNER, group_id=film.group_id,
                                  title=TITLE)
    kept_files = sorted(stores.videos.iter_keys())
    models = CancelFails(statuses=(job_status("running", "making_clips", 10),))

    outcome = _build(conn, models, stores, film, tmp_path / "work",
                     cancelled=lambda: bool(models.polls))

    assert isinstance(outcome, Cancelled), outcome
    assert models.cancelled == [JOB]
    assert conn.execute("SELECT count(*) FROM videos WHERE status = 'failed'").fetchone()[0] == 0
    _previous_video_kept(conn, stores, film, previous, kept_files)


def test_an_app_restart_cancels_every_interrupted_job_when_one_cancel_fails(
        settings, monkeypatch):
    # One cancel that fails must not leave the next interrupted job's rented GPU running.
    class FirstCancelFails(FakeVideoModels):
        def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
            super().cancel_film(job, timeout=timeout)
            if job == OTHER_JOB:
                raise httpx.ConnectError("QA models service down")

    app = _app(settings, monkeypatch, FakeVideoModels())
    conn = app.state.context.conn
    film = make_ready_film(conn, _stores(settings), seconds=QUICK_SHOTS)
    insert_attempt(conn, owner_id=OWNER, group_id=film.group_id, status="running",
                   decisions={"job": OTHER_JOB})
    insert_attempt(conn, owner_id=OWNER, group_id=film.group_id, status="running",
                   language="ru", decisions={"job": JOB})
    after = FirstCancelFails()

    restarted = _app(settings, monkeypatch, after)
    with TestClient(restarted):
        both = _wait_until(lambda: {OTHER_JOB, JOB} <= set(after.cancelled),
                           timeout=EVENT_WAIT_S)

    assert both, after.cancelled
