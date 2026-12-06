"""A remake whose bytes equal the old video's keeps its files (`feed/video_store.py`,
design §11.2): the keys are content-addressed, so the old and new rows share them."""

from feed.video_store import FinishedVideo, film_video, finish_video, start_video
from storage.local import LocalStorage

OWNER = 1
GROUP = 7
TITLE = "Harbour morning"
VIDEO_KEY = "e3/02/same.mp4"
POSTER_KEY = "09/89/same.jpg"


def _finish_same_bytes(conn, videos: LocalStorage) -> int:
    video_id = start_video(conn, OWNER, GROUP, "en", TITLE)
    videos.write(VIDEO_KEY, b"\x00\x00\x00\x18ftypmp42same")
    videos.write(POSTER_KEY, b"\xff\xd8\xffsame")
    finish_video(conn, videos, video_id, FinishedVideo(
        storage_key=VIDEO_KEY, poster_key=POSTER_KEY, seconds=12.0, width=1280, height=720,
        bytes=16, model="fake-video"))
    return video_id


def test_a_remake_with_the_same_bytes_keeps_the_new_videos_files(conn, tmp_path):
    videos = LocalStorage(tmp_path / "videos")
    _finish_same_bytes(conn, videos)

    remade = _finish_same_bytes(conn, videos)

    current = film_video(conn, OWNER, GROUP, "en")
    assert current is not None and current.id == remade
    assert videos.exists(VIDEO_KEY)
    assert videos.exists(POSTER_KEY)
