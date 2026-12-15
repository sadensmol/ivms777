"""TECH-85 regression tests found in QA verify (design §11.2)."""

from feed.video import build_video
from feed.video_store import film_video
from tests.test_video_build_qa import (
    LANGUAGE,
    OWNER,
    PLANNER,
    FakeVideoModels,
    make_ready_film,
    stores_at,
)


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
