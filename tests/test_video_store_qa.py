"""TECH-85 AC4, AC7, AC8, AC11: generated videos in the library (`feed/video_store.py`,
design §6, §11.2)."""

import pytest

from feed.video_store import (
    FinishedVideo,
    fail_video,
    film_video,
    finish_video,
    latest_attempt,
    list_ready_videos,
    read_video,
    start_video,
)
from storage.local import LocalStorage

OWNER = 1
OTHER_OWNER = 2
GROUP = 7
TITLE = "Harbour morning"
FIRST_SECONDS = 41.5
SECOND_SECONDS = 43.0


@pytest.fixture
def videos(tmp_path) -> LocalStorage:
    return LocalStorage(tmp_path / "videos")


def _finished(videos: LocalStorage, name: str, seconds: float) -> FinishedVideo:
    storage_key, poster_key = f"{name}.mp4", f"{name}.jpg"
    videos.write(storage_key, b"\x00\x00\x00\x18ftypmp42" + name.encode())
    videos.write(poster_key, b"\xff\xd8\xff" + name.encode())
    return FinishedVideo(storage_key=storage_key, poster_key=poster_key, seconds=seconds,
                         width=1280, height=720, bytes=20, model="fake-video",
                         decisions={"prompts": [name]})


def _ready(conn, videos: LocalStorage, name: str, *, owner_id: int = OWNER,
           language: str = "en", seconds: float = FIRST_SECONDS) -> int:
    video_id = start_video(conn, owner_id, GROUP, language, TITLE)
    finish_video(conn, videos, video_id, _finished(videos, name, seconds))
    return video_id


def test_a_finished_video_is_listed_as_a_ready_generated_item(conn, videos):
    video_id = start_video(conn, OWNER, GROUP, "en", TITLE)
    finish_video(conn, videos, video_id, _finished(videos, "first", FIRST_SECONDS))

    video = read_video(conn, OWNER, video_id)
    assert video is not None
    assert (video.status, video.generated, video.title, video.language, video.group_id) == (
        "ready", True, TITLE, "en", GROUP)
    assert (video.storage_key, video.poster_key, video.seconds) == (
        "first.mp4", "first.jpg", FIRST_SECONDS)
    assert [listed.id for listed in list_ready_videos(conn, OWNER)] == [video_id]
    assert conn.execute("SELECT generated FROM videos WHERE id = ?",
                        (video_id,)).fetchone()[0] == 1


def test_a_running_or_failed_attempt_is_not_listed_and_records_its_reason(conn, videos):
    video_id = start_video(conn, OWNER, GROUP, "en", TITLE)
    running = latest_attempt(conn, OWNER, GROUP, "en")
    assert running is not None and running.status == "running"
    assert list_ready_videos(conn, OWNER) == []

    fail_video(conn, video_id, "the clip call failed: 500")

    failed = latest_attempt(conn, OWNER, GROUP, "en")
    assert failed is not None
    assert (failed.id, failed.status, failed.error) == (
        video_id, "failed", "the clip call failed: 500")
    assert list_ready_videos(conn, OWNER) == []
    assert film_video(conn, OWNER, GROUP, "en") is None


def test_a_new_video_replaces_the_old_one_only_once_it_is_finished(conn, videos):
    old_id = _ready(conn, videos, "old")

    new_id = start_video(conn, OWNER, GROUP, "en", TITLE)
    while_running = film_video(conn, OWNER, GROUP, "en")
    assert while_running is not None and while_running.id == old_id
    assert videos.exists("old.mp4")
    finish_video(conn, videos, new_id, _finished(videos, "new", SECOND_SECONDS))

    current = film_video(conn, OWNER, GROUP, "en")
    assert current is not None and current.id == new_id
    assert read_video(conn, OWNER, old_id) is None
    assert [listed.id for listed in list_ready_videos(conn, OWNER)] == [new_id]
    assert not videos.exists("old.mp4")
    assert not videos.exists("old.jpg")
    assert videos.exists("new.mp4")


def test_a_failed_new_attempt_keeps_the_old_video_and_its_files(conn, videos):
    old_id = _ready(conn, videos, "old")

    new_id = start_video(conn, OWNER, GROUP, "en", TITLE)
    fail_video(conn, new_id, "ffmpeg could not join the clips")

    current = film_video(conn, OWNER, GROUP, "en")
    assert current is not None and current.id == old_id
    assert videos.exists("old.mp4") and videos.exists("old.jpg")
    assert [listed.id for listed in list_ready_videos(conn, OWNER)] == [old_id]


def test_a_new_video_in_another_language_keeps_the_first_one(conn, videos):
    english = _ready(conn, videos, "english")

    russian = _ready(conn, videos, "russian", language="ru", seconds=SECOND_SECONDS)

    kept = film_video(conn, OWNER, GROUP, "en")
    assert kept is not None and kept.id == english
    made = film_video(conn, OWNER, GROUP, "ru")
    assert made is not None and made.id == russian
    assert videos.exists("english.mp4")


def test_another_owner_cannot_read_or_list_a_video(conn, videos):
    video_id = _ready(conn, videos, "mine")
    assert read_video(conn, OWNER, video_id) is not None

    assert read_video(conn, OTHER_OWNER, video_id) is None
    assert list_ready_videos(conn, OTHER_OWNER) == []
    assert film_video(conn, OTHER_OWNER, GROUP, "en") is None
