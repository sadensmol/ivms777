"""TECH-85 AC5: a generated video is a library item of its own, kept out of every
library process (design §6, §11.2)."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, current_signature, replace_memories
from feed.video_store import FinishedVideo, finish_video, list_ready_videos, start_video
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.test_video_build_qa import insert_ready_video
from web.app import create_app

OWNER = 1
TITLE = "Harbour morning"
LIBRARY_TABLES = ("photos", "jobs", "photo_tags", "photo_fts", "photo_facets", "faces",
                  "group_photos", "groups", "tags")


def _counts(conn) -> dict[str, int]:
    return {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in LIBRARY_TABLES}


def _library(conn) -> int:
    ids = [add_photo(conn, owner_id=OWNER, content_hash=f"iso{n}", thumb_key=f"iso{n}.jpg",
                     ai_title=f"pier {n}", caption=f"pier {n}", width=640, height=480,
                     shot_at=f"2025-07-1{n}T10:00:00")
           for n in range(3)]
    replace_memories(conn, OWNER, [Memory(TITLE, "A morning.", ids, "sig")])
    conn.commit()
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()[0]


def test_saving_a_video_adds_it_to_the_library_and_touches_no_photo_data(conn, tmp_path):
    group_id = _library(conn)
    videos = LocalStorage(tmp_path / "videos")
    before = _counts(conn)
    signature = current_signature(conn, OWNER)

    video_id = start_video(conn, OWNER, group_id, "en", TITLE)
    videos.write("v.mp4", b"\x00\x00\x00\x18ftypmp42")
    videos.write("v.jpg", b"\xff\xd8\xff")
    finish_video(conn, videos, video_id, FinishedVideo(
        storage_key="v.mp4", poster_key="v.jpg", seconds=12.0, width=1280, height=720,
        bytes=12, model="fake-video"))

    assert [video.id for video in list_ready_videos(conn, OWNER)] == [video_id]
    assert _counts(conn) == before
    assert current_signature(conn, OWNER) == signature


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_a_video_is_in_the_generated_videos_grid_and_not_in_the_photo_grid(client, settings):
    conn = client.app.state.context.conn
    group_id = _library(conn)
    video_id = insert_ready_video(conn, LocalStorage(settings.videos_dir), owner_id=OWNER,
                                  group_id=group_id, title="Only in the video grid")

    videos_grid = client.get("/library/videos")
    photo_grid = client.get("/library")

    assert videos_grid.status_code == 200
    assert f"/video/{video_id}" in videos_grid.text
    assert photo_grid.status_code == 200
    assert f"/video/{video_id}" not in photo_grid.text
    assert "Only in the video grid" not in photo_grid.text
