"""TECH-85 AC3: ffmpeg joins the clips into one film-long MP4 (`feed/stitch.py`, design
§11.2).

The clips are one-colour GIFs and the audio is two sine tones, so the output can be
read back with the `imageio-ffmpeg` binary: which colour plays when, and how loud the
music is under the voice.
"""

import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from feed.stitch import PlacedClip, StitchFailed, StitchJob, stitch
from storage.wav import encode_wav

FPS = 24
WIDTH, HEIGHT = 1280, 720
SHOT_S = 2.0
TAIL_S = 1.2
FILM_S = 8.0
VOICE_END_S = 3.0
VOICE_HZ = 1000.0
MUSIC_HZ = 440.0
AUDIO_RATE = 16000
PROBE_SIZE = (32, 18)

RED = (220, 20, 20)
GREEN = (20, 220, 20)
BLUE = (20, 20, 220)
WHITE = (235, 235, 235)
# (colour, start, transition, transition seconds) — one of each kind the film maps.
SHOTS = (
    (RED, 0.0, "none", 0.0),
    (GREEN, 2.0, "cut", 0.0),
    (BLUE, 4.0, "dissolve", 0.8),
    (WHITE, 6.0, "dip", 1.1),
)


def _gif(path: Path, color: tuple[int, int, int], seconds: float,
         size: tuple[int, int] = (160, 90)) -> Path:
    frames = [Image.new("RGB", size, color) for _ in range(round(seconds * 10))]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return path


def _wav(path: Path, hz: float, seconds: float, *, until: float, rate: int) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    samples = np.where(t < until, 0.4 * np.sin(2 * math.pi * hz * t), 0.0).astype(np.float32)
    path.write_bytes(encode_wav(samples, rate))
    return path


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe(path: Path) -> str:
    return subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, check=False).stderr


def _duration(probe: str) -> float:
    found = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", probe)
    assert found, probe
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _frames(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-vf",
         f"fps={FPS},scale={PROBE_SIZE[0]}:{PROBE_SIZE[1]}", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, PROBE_SIZE[1], PROBE_SIZE[0], 3)


def _color_at(frames: np.ndarray, seconds: float) -> np.ndarray:
    frame = frames[min(round(seconds * FPS), len(frames) - 1)]
    return frame[6:12, 12:20].reshape(-1, 3).mean(axis=0)


def _is(color: np.ndarray, wanted: tuple[int, int, int]) -> bool:
    return bool(np.all(np.abs(color - np.array(wanted)) <= 50))


def _audio(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
         "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _tone(samples: np.ndarray, hz: float, start: float, end: float) -> float:
    window = samples[int(start * AUDIO_RATE):int(end * AUDIO_RATE)]
    t = np.arange(len(window)) / AUDIO_RATE
    return float(abs(np.dot(window, np.exp(-2j * math.pi * hz * t))) * 2 / max(len(window), 1))


@pytest.fixture(scope="module")
def stitched(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stitch")
    clips = [
        PlacedClip(path=_gif(folder / f"clip{index}.gif", color, SHOT_S + TAIL_S), at=at,
                   seconds=SHOT_S, transition=transition, transition_seconds=transition_s)
        for index, (color, at, transition, transition_s) in enumerate(SHOTS)
    ]
    job = StitchJob(
        clips=clips,
        narration=_wav(folder / "narration.wav", VOICE_HZ, FILM_S, until=VOICE_END_S,
                       rate=24000),
        music=_wav(folder / "music.wav", MUSIC_HZ, FILM_S, until=FILM_S, rate=44100),
        voice_spans=[(0.0, VOICE_END_S)],
        seconds=FILM_S,
        out=folder / "film.mp4",
        poster=folder / "poster.jpg",
    )
    return job, stitch(job)


def test_the_film_is_one_720p_24fps_h264_aac_mp4_as_long_as_the_film(stitched):
    job, result = stitched

    assert (result.width, result.height) == (WIDTH, HEIGHT)
    assert abs(result.seconds - FILM_S) <= 0.5
    assert job.out.is_file()
    assert result.bytes == job.out.stat().st_size
    assert job.poster.read_bytes()[:2] == b"\xff\xd8"
    probe = _probe(job.out)
    assert re.search(r"Video: h264\b", probe), probe
    assert f"{WIDTH}x{HEIGHT}" in probe, probe
    assert re.search(r"\b24 fps\b", probe), probe
    assert re.search(r"Audio: aac\b", probe), probe
    assert abs(_duration(probe) - FILM_S) <= 0.5


def test_each_shot_plays_at_its_time_with_its_transition(stitched):
    job, _ = stitched
    assert job.out.is_file()

    frames = _frames(job.out)

    for color, at, _, _ in SHOTS:
        assert _is(_color_at(frames, at + SHOT_S / 2 + 0.3), color), (color, at)
    # cut: the old shot until its time, the new one right after it (within 0.1 s).
    assert _is(_color_at(frames, 2.0 - 0.15), RED)
    assert _is(_color_at(frames, 2.0 + 0.15), GREEN)
    # dissolve: for a moment both green and blue are on screen.
    around_dissolve = [_color_at(frames, 4.0 + step / FPS) for step in range(-FPS, FPS)]
    assert any(c[1] > 60 and c[2] > 60 for c in around_dissolve)
    # dip: the picture goes through black between blue and white.
    around_dip = [_color_at(frames, 6.0 + step / FPS) for step in range(-FPS - 4, FPS + 4)]
    assert min(float(c.max()) for c in around_dip) < 50


def test_the_narration_plays_from_zero_and_the_music_is_lowered_under_it(stitched):
    job, _ = stitched
    assert job.out.is_file()

    samples = _audio(job.out)

    voice_while_speaking = _tone(samples, VOICE_HZ, 0.1, VOICE_END_S - 0.3)
    voice_after = _tone(samples, VOICE_HZ, VOICE_END_S + 1.0, FILM_S - 0.5)
    assert voice_while_speaking > 5 * max(voice_after, 1e-4)
    music_under_voice = _tone(samples, MUSIC_HZ, 0.5, VOICE_END_S - 0.3)
    music_alone = _tone(samples, MUSIC_HZ, VOICE_END_S + 1.0, FILM_S - 0.5)
    assert music_alone > 0.01
    assert music_under_voice < 0.6 * music_alone


def test_a_portrait_clip_fills_the_720p_frame(tmp_path):
    job = StitchJob(
        clips=[PlacedClip(path=_gif(tmp_path / "portrait.gif", RED, 2.5, size=(90, 160)),
                          at=0.0, seconds=2.0, transition="none", transition_seconds=0.0)],
        narration=_wav(tmp_path / "narration.wav", VOICE_HZ, 2.0, until=1.0, rate=24000),
        music=None,
        voice_spans=[(0.0, 1.0)],
        seconds=2.0,
        out=tmp_path / "portrait.mp4",
        poster=tmp_path / "portrait.jpg",
    )

    result = stitch(job)

    assert (result.width, result.height) == (WIDTH, HEIGHT)
    assert f"{WIDTH}x{HEIGHT}" in _probe(job.out)
    assert _is(_color_at(_frames(job.out), 1.0), RED)


def test_a_clip_ffmpeg_cannot_read_raises_stitch_failed(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    job = StitchJob(
        clips=[PlacedClip(path=broken, at=0.0, seconds=2.0, transition="none",
                          transition_seconds=0.0)],
        narration=_wav(tmp_path / "narration.wav", VOICE_HZ, 2.0, until=1.0, rate=24000),
        music=None,
        voice_spans=[(0.0, 1.0)],
        seconds=2.0,
        out=tmp_path / "broken-out.mp4",
        poster=tmp_path / "broken-out.jpg",
    )

    with pytest.raises(StitchFailed):
        stitch(job)
