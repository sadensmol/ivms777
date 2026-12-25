import sys
import threading
import time

import imageio_ffmpeg
import pytest

from ingest import video
from ingest.video import VideoMetadata, probe_video
from ingest.worker import drain
from storage.local import LocalStorage
from tests.factories import receive_clip
from tests.fixtures import CLIP_CAMERA, CLIP_SIZE, make_clip, sha

DURATION_TOLERANCE_S = 0.5


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        pytest.param(4.0, (2.0,), id="short-one-sample"),
        pytest.param(10.0, (5.0,), id="ten-seconds-one-sample"),
        pytest.param(10.5, (2.625, 7.875), id="just-over-ten-two-samples"),
        pytest.param(24.5, (24.5 / 6, 24.5 / 2, 24.5 * 5 / 6), id="three-samples"),
    ],
)
def test_samples_sit_at_the_midpoints_of_equal_spans(seconds, expected):
    assert VideoMetadata(seconds=seconds).sample_timestamps() == pytest.approx(expected)


def test_a_long_clip_is_sampled_at_most_twelve_times():
    samples = VideoMetadata(seconds=3600.0).sample_timestamps()

    assert samples == pytest.approx(tuple(150.0 + 300.0 * n for n in range(12)))


def test_probe_reads_duration_size_capture_date_and_camera(tmp_path):
    clip = make_clip(tmp_path / "clip.mov", ("red", "blue"), 3.0, tagged=True)

    facts = probe_video(clip)

    assert facts.seconds == pytest.approx(6.0, abs=DURATION_TOLERANCE_S)
    assert (facts.width, facts.height) == CLIP_SIZE
    assert facts.shot_at is not None
    assert facts.shot_at.startswith("2025-07-12")
    assert facts.camera == CLIP_CAMERA


def test_probe_leaves_absent_capture_facts_unknown(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4", ("green",), 2.0)

    facts = probe_video(clip)

    assert facts.seconds == pytest.approx(2.0, abs=DURATION_TOLERANCE_S)
    assert facts.shot_at is None
    assert facts.camera is None


def test_probe_reports_the_display_rotation_of_an_upright_phone_clip(tmp_path):
    clip = make_clip(tmp_path / "upright.mov", ("red",), 2.0, rotation=90)

    facts = probe_video(clip)

    assert facts.seconds > 0
    assert facts.rotation % 180 == 90


STALL_S = 40
DEADLINE_BOUND_S = 15
STALLING_FFMPEG = """
import os, sys, time
if "-progress" in sys.argv:
    time.sleep({stall})
    sys.exit(0)
os.execv(os.environ["REAL_FFMPEG"], [os.environ["REAL_FFMPEG"], *sys.argv[1:]])
"""


def test_probe_refuses_a_concat_script_that_reads_a_neighbouring_file(tmp_path):
    # S1: ffmpeg auto-detected the concat demuxer and read another local file.
    make_clip(tmp_path / "neighbour.mp4", ("blue",), 2.0)
    script = tmp_path / "clip.mov"
    script.write_text("ffconcat version 1.0\nfile neighbour.mp4\nduration 2.0\n")

    with pytest.raises(video.UnreadableVideoError):
        probe_video(script)


def test_a_stalled_transcode_is_stopped_at_its_deadline(tmp_path, monkeypatch):
    # S2: the progress read loop had no deadline, so a stalled transcode ran forever.
    clip = make_clip(tmp_path / "clip.mp4", ("red",), 2.0)
    fake = tmp_path / "stalling-ffmpeg"
    fake.write_text(f"#!{sys.executable}\n{STALLING_FFMPEG.format(stall=STALL_S)}")
    fake.chmod(0o755)
    monkeypatch.setenv("REAL_FFMPEG", imageio_ffmpeg.get_ffmpeg_exe())
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(fake))
    monkeypatch.setattr(video, "TRANSCODE_MIN_TIMEOUT_S", 1)
    monkeypatch.setattr(video, "TRANSCODE_SECONDS_PER_CLIP_SECOND", 1)
    derived = LocalStorage(tmp_path / "derived")
    params = video.PrepareParams(
        source=clip,
        content_hash=sha(clip.read_bytes()),
        metadata=VideoMetadata(seconds=2.0, width=CLIP_SIZE[0], height=CLIP_SIZE[1]),
        frame_edge=320,
    )
    outcome: list[BaseException | None] = []

    def prepare():
        try:
            video.prepare_video(params, derived)
            outcome.append(None)
        except BaseException as error:  # noqa: BLE001 - the test asserts on it
            outcome.append(error)

    started = time.monotonic()
    worker = threading.Thread(target=prepare, daemon=True)
    worker.start()
    worker.join(timeout=DEADLINE_BOUND_S)

    assert not worker.is_alive(), (
        f"transcode still running after {time.monotonic() - started:.0f} s"
    )
    assert outcome and outcome[0] is not None
    assert not derived.exists(video.playback_key(params.content_hash))


def test_a_clip_transcode_that_reaches_its_deadline_fails_at_once_without_a_retry(
    conn, tmp_path, monkeypatch
):
    # rv1-b5: a timed-out transcode went back to pending, so one clip held the shared
    # worker for up to three deadlines.
    originals = LocalStorage(tmp_path / "originals")
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("red",), 2.0)
    photo_id = receive_clip(conn, originals, clip, rel_path="Trip/clip.mp4").photo_id
    fake = tmp_path / "stalling-ffmpeg"
    fake.write_text(f"#!{sys.executable}\n{STALLING_FFMPEG.format(stall=STALL_S)}")
    fake.chmod(0o755)
    monkeypatch.setenv("REAL_FFMPEG", imageio_ffmpeg.get_ffmpeg_exe())
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(fake))
    monkeypatch.setattr(video, "TRANSCODE_MIN_TIMEOUT_S", 1)
    monkeypatch.setattr(video, "TRANSCODE_SECONDS_PER_CLIP_SECOND", 1)
    derived = LocalStorage(tmp_path / "derived")

    drain(conn, {"video_prepare": video.video_prepare_handler(originals, derived, 320)})

    job = conn.execute(
        "SELECT status, attempts FROM jobs WHERE photo_id = ? AND stage = 'video_prepare'",
        (photo_id,),
    ).fetchone()
    assert (job["status"], job["attempts"]) == ("failed", 1)
    assert not derived.exists(video.playback_key(sha(clip.read_bytes())))
