import pytest

from ingest.video import VideoMetadata, probe_video
from tests.fixtures import CLIP_CAMERA, CLIP_SIZE, make_clip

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
