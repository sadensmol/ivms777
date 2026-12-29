"""Generated videos (design §6, §11.2): one anemica film job from a ready film, the models
calls, stitching one MP4, storing and replacing a video, and keeping videos out of the photo
library. The models client is a fake at its real contract: the film job answers a real MP4
per shot made with the `imageio-ffmpeg` binary, so the real stitch runs. The helpers at the
top are shared with `tests/test_web_video.py`."""

import base64
import functools
import io
import json
import logging
import math
import re
import sqlite3
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from albums.memory_store import Memory, current_signature, replace_memories
from feed import video as video_module
from feed.build import Cancelled
from feed.director import Edit, Move, Shot
from feed.motion import ShotFacts, motion_prompts, template_prompt
from feed.stitch import PlacedClip, StitchFailed, StitchJob, stitch
from feed.store import Presentation, save_presentation
from feed.video import (
    IMAGE_EDGE,
    StoryRefused,
    StoryShot,
    VideoFailed,
    VideoStorage,
    build_story_video,
    build_video,
    plan_clips,
    story_shots,
)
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
from inference.models_client import FilmError, FilmShot, FilmStatus, VideoSpec
from storage.keys import content_key
from storage.local import LocalStorage
from storage.wav import encode_wav
from tests.factories import add_photo

OWNER = 1
LANGUAGE = "en"
TITLE = "Harbour morning"
PLANNER = "fake-planner"
WAIT_S = 10.0
SHORT_SHOT_S = 1.5
LONG_SHOT_S = 5.0
NOW = "2026-01-01T00:00:00"
CLEANUP_SHOT_S = 0.25
CLIP_SIZE = (64, 48)
VOICE_RATE = 24000
MUSIC_RATE = 44100
JOB = "4f1d2c8e-6a3b-4c51-9d0e-2b7f8a9c1e55"
VIDEO_MODEL = "anemica-wan2.2-i2v"
OFFERED = VideoSpec(offered=True, model=VIDEO_MODEL, reason=None)
NO_TOKEN = VideoSpec(offered=False, model=None, reason="no anemica token is set on this device")
DEFAULT_SECONDS_SENT = [3, 5, 2]
MAX_EDGE = 832
MAX_BODY_BYTES = 24 * 1024 * 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadyShot:
    photo_id: int
    color: tuple[int, int, int]
    description: str
    subject: str
    setting: str
    line: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Film:
    group_id: int
    shots: tuple[ReadyShot, ...]
    seconds: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipCall:
    image: bytes
    prompt: str
    seconds: float
    last_frame: bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class LegacyClip:
    video: bytes
    last_frame: bytes
    seconds: float
    fps: int
    width: int
    height: int
    model: str


SHOT_FACTS = (
    ((200, 30, 30), "A red fishing boat tied at the old pier", "boat", "harbour",
     "We got up before the gulls did."),
    ((30, 200, 30), "Green nets drying on the harbour wall", "nets", "quay",
     "The nets were still wet from the night."),
    ((30, 30, 200), "A blue door of the lighthouse keeper's cottage", "lighthouse", "coast",
     "And the lighthouse was already awake."),
)


def stores_at(root: Path) -> VideoStorage:
    return VideoStorage(audio=LocalStorage(root / "audio"),
                        originals=LocalStorage(root / "originals"),
                        derived=LocalStorage(root / "thumbs"),
                        videos=LocalStorage(root / "videos"))


@functools.lru_cache(maxsize=32)
def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), color).save(buffer, format="PNG")
    return buffer.getvalue()


def mean_color(image: bytes) -> tuple[int, int, int]:
    with Image.open(io.BytesIO(image)) as picture:
        pixel = picture.convert("RGB").resize((1, 1)).getpixel((0, 0))
    return (int(pixel[0]), int(pixel[1]), int(pixel[2]))


def close_color(seen: tuple[int, int, int], wanted: tuple[int, int, int]) -> bool:
    return all(abs(a - b) <= 40 for a, b in zip(seen, wanted, strict=True))


def _tag(conn, photo_id: int, dimension: str, label: str) -> None:
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES (?, ?)", (dimension, label))
    tag_id = conn.execute("SELECT id FROM tags WHERE dimension = ? AND label = ?",
                          (dimension, label)).fetchone()[0]
    conn.execute("INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'qa')",
                 (photo_id, tag_id))


def make_ready_film(conn, stores: VideoStorage, *, owner_id: int = OWNER,
                    seconds: tuple[float, ...] = (SHORT_SHOT_S, LONG_SHOT_S, SHORT_SHOT_S),
                    colors: tuple[tuple[int, int, int], ...] | None = None,
                    title: str = TITLE, photo_size: tuple[int, int] = (320, 240)) -> Film:
    """One memory of the owner with a READY English film: its photos (originals and
    thumbs stored, described and tagged), the timeline, the narration and the music."""
    shots: list[ReadyShot] = []
    for index in range(len(seconds)):
        color, description, subject, setting, line = SHOT_FACTS[index % len(SHOT_FACTS)]
        color = colors[index] if colors else color
        content_hash = f"qa-o{owner_id}-s{index}-{color[0]}-{color[1]}-{color[2]}"
        thumb_key = f"{content_hash}.jpg"
        photo_id = add_photo(conn, owner_id=owner_id, content_hash=content_hash,
                             thumb_key=thumb_key, width=photo_size[0], height=photo_size[1],
                             ai_title=subject, ai_description=description,
                             shot_at=f"2025-07-12T1{index % 10}:00:00")
        stores.originals.write(content_key(content_hash, ".jpg"), _jpeg(color, photo_size))
        stores.derived.write(thumb_key, _jpeg(color, (160, 120)))
        _tag(conn, photo_id, "subject", subject)
        _tag(conn, photo_id, "setting", setting)
        shots.append(ReadyShot(photo_id=photo_id, color=color, description=description,
                               subject=subject, setting=setting, line=line))
    replace_memories(conn, owner_id, [Memory(title, "A morning at the harbour.",
                                             [shot.photo_id for shot in shots], "sig")])
    group_id = conn.execute("SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'",
                            (owner_id,)).fetchone()[0]

    placed: list[Shot] = []
    at = 0.0
    for index, (shot, length) in enumerate(zip(shots, seconds, strict=True)):
        transition = "none" if index == 0 else ("dissolve" if index == 1 else "cut")
        placed.append(Shot(
            photo_id=shot.photo_id, seconds=length,
            move=Move(1.0, 1.06, 0.0, 0.0, 0.0, 0.0, "in-out"),
            transition=transition,
            transition_seconds={"none": 0.0, "dissolve": 0.8, "cut": 0.0}[transition],
            grade="neutral", line=shot.line, hero=False, at=round(at, 3)))
        at += length
    total = round(at, 3)
    edit = Edit(shots=tuple(placed), grade="neutral",
                narration=" ".join(shot.line for shot in shots))
    passages = [
        {"n": index, "text": shot.line, "start": placed[index].at,
         "end": round(placed[index].at + seconds[index] * 0.8, 3), "photo": index,
         "photo_id": shot.photo_id, "voice_asked": "", "voice_used": "af_heart"}
        for index, shot in enumerate(shots)
    ]
    script = {"token": "qa", "narrator_asked": "", "narrator_used": "af_heart", "cards": [],
              "score_plan": [], "music_prompt": "warm ambient drone"}
    narration_key = f"qa-narration-{owner_id}.wav"
    music_key = f"qa-music-{owner_id}.wav"
    voice_t = np.arange(int(total * VOICE_RATE)) / VOICE_RATE
    stores.audio.write(narration_key, encode_wav(
        (0.3 * np.sin(2 * math.pi * 1000 * voice_t)).astype(np.float32), VOICE_RATE))
    music_t = np.arange(int(total * MUSIC_RATE)) / MUSIC_RATE
    tone = (0.3 * np.sin(2 * math.pi * 440 * music_t)).astype(np.float32)
    stores.audio.write(music_key, encode_wav(np.stack([tone, tone]), MUSIC_RATE))
    save_presentation(conn, Presentation(
        group_id=group_id, language=LANGUAGE, signature="sig",
        timeline={**edit.as_dict(), "passages": passages, "script": script},
        music_key=music_key, narration_key=narration_key, status="ready",
        decisions={"language": LANGUAGE,
                   "film": {"runtime": total, "shots": len(shots),
                            "narration_seconds": total, "conductor_kept_timing": True}},
    ))
    conn.commit()
    return Film(group_id=group_id, shots=tuple(shots), seconds=total)


def insert_ready_video(conn, videos: LocalStorage, *, owner_id: int, group_id: int,
                       title: str, language: str = LANGUAGE, created_at: str = NOW) -> int:
    """A ready generated video row with its MP4 and poster in the store."""
    cursor = conn.execute(
        "INSERT INTO videos(owner_id, group_id, language, title, generated, status,"
        " storage_key, poster_key, seconds, width, height, bytes, model, decisions_json,"
        " created_at, updated_at) VALUES (?, ?, ?, ?, 1, 'ready', '', '', 42.0, 1280, 720,"
        " 0, 'fake-video', '{}', ?, ?)",
        (owner_id, group_id, language, title, created_at, created_at))
    video_id = int(cursor.lastrowid)
    payload = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 8
    storage_key, poster_key = f"qa-video-{video_id}.mp4", f"qa-video-{video_id}.jpg"
    videos.write(storage_key, payload)
    videos.write(poster_key, _jpeg((90, 90, 90), (128, 72)))
    conn.execute("UPDATE videos SET storage_key = ?, poster_key = ?, bytes = ? WHERE id = ?",
                 (storage_key, poster_key, len(payload), video_id))
    conn.commit()
    return video_id


def insert_attempt(conn, *, owner_id: int, group_id: int, status: str,
                   error: str | None = None, language: str = LANGUAGE,
                   decisions: dict | None = None) -> int:
    cursor = conn.execute(
        "INSERT INTO videos(owner_id, group_id, language, title, generated, status, error,"
        " decisions_json, created_at, updated_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)",
        (owner_id, group_id, language, TITLE, status, error,
         None if decisions is None else json.dumps(decisions), NOW, NOW))
    conn.commit()
    return int(cursor.lastrowid)


_CLIP_CACHE: dict[tuple[tuple[int, int, int], float], bytes] = {}


def mp4_clip(color: tuple[int, int, int], seconds: float) -> bytes:
    """A real H.264 MP4 of one colour, made with the `imageio-ffmpeg` binary."""
    cached = _CLIP_CACHE.get((color, seconds))
    if cached is not None:
        return cached
    import imageio_ffmpeg

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "clip.mp4"
        hex_color = "0x{:02x}{:02x}{:02x}".format(*color)
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i",
             f"color=c={hex_color}:s={CLIP_SIZE[0]}x{CLIP_SIZE[1]}:r=24:d={seconds:.3f}",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
            check=True, capture_output=True)
        data = out.read_bytes()
    _CLIP_CACHE[(color, seconds)] = data
    return data


def job_status(status: str = "running", stage: str = "making_clips", percent: int = 0, *,
               ready: Sequence[int] = (), error: FilmError | None = None) -> FilmStatus:
    return FilmStatus(status=status, stage=stage, percent=percent, error=error,
                      shots_ready=tuple(ready))


class FakeVideoModels:
    """The calls a video job makes: the planner (`text_complete`), the film job
    (`video_spec`, `start_film`, `film_status`, `film_clip`, `cancel_film`) and the
    per-clip `video_clip` the tree had before TECH-186.

    `statuses` answer the polls in order and the last one repeats; an exception among
    them is raised. With none, the job is finished at the first poll. `hold_first` keeps
    the first clip call or the first poll open until `release` is set, `hold_poll` the
    poll of that index. `missing_shots` answer 404 for those clips. `set_video_token`
    records the token and offers video (or raises `token_error`); `clear_video_token`
    turns video off."""

    def __init__(self, *, clip_error: Exception | None = None, broken_clips: bool = False,
                 hold_first: bool = False, planner_answer: str = "not json",
                 spec: VideoSpec = OFFERED,
                 statuses: Sequence[FilmStatus | Exception] = (),
                 start_error: Exception | None = None, hold_poll: int | None = None,
                 missing_shots: frozenset[int] = frozenset(),
                 on_poll: Callable[[], None] | None = None,
                 token_error: Exception | None = None) -> None:
        self.clips: list[ClipCall] = []
        self.pictures: list[bytes] = []
        self.films: list[tuple[FilmShot, ...]] = []
        self.polls: list[str] = []
        self.fetched: list[tuple[str, int]] = []
        self.cancelled: list[str] = []
        self.planner_calls: list[list[dict]] = []
        self.tokens: list[str] = []
        self.token_clears = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self._clip_error = clip_error
        self._broken_clips = broken_clips
        self._hold_first = hold_first
        self._planner_answer = planner_answer
        self._spec = spec
        self._statuses = tuple(statuses)
        self._start_error = start_error
        self._hold_poll = 0 if hold_first and hold_poll is None else hold_poll
        self._missing_shots = missing_shots
        self._on_poll = on_poll
        self._token_error = token_error
        self._lock = threading.Lock()

    def text_complete(self, model, messages, *, json_schema=None, **kw) -> str:
        with self._lock:
            self.planner_calls.append(list(messages))
        return self._planner_answer

    def video_spec(self, *, timeout: float = 3.0) -> VideoSpec:
        return self._spec

    def set_video_token(self, token: str, *, timeout: float = 30.0) -> VideoSpec:
        with self._lock:
            self.tokens.append(token)
        if self._token_error is not None:
            raise self._token_error
        self._spec = OFFERED
        return self._spec

    def clear_video_token(self, *, timeout: float = 30.0) -> VideoSpec:
        with self._lock:
            self.token_clears += 1
        self._spec = NO_TOKEN
        return self._spec

    def start_film(self, shots: list[FilmShot], *, timeout: float = 120.0) -> str:
        with self._lock:
            self.films.append(tuple(shots))
            self.pictures.extend(shot.image for shot in shots)
        if self._start_error is not None:
            raise self._start_error
        return JOB

    def film_status(self, job: str, *, timeout: float = 30.0) -> FilmStatus:
        with self._lock:
            index = len(self.polls)
            self.polls.append(job)
        if self._on_poll is not None:
            self._on_poll()
        if index == self._hold_poll:
            self.entered.set()
            self.release.wait(WAIT_S)
        if not self._statuses:
            shots = len(self.films[-1]) if self.films else 0
            return job_status("succeeded", "finished", 100, ready=range(shots))
        answer = self._statuses[min(index, len(self._statuses) - 1)]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def film_clip(self, job: str, shot: int, *, timeout: float = 300.0) -> bytes:
        with self._lock:
            self.fetched.append((job, shot))
        if shot in self._missing_shots:
            raise _status_error(404, f"QA-NO-CLIP-FOR-SHOT-{shot}")
        if self._broken_clips:
            return b"this is not an mp4"
        sent = self.films[-1][shot]
        return mp4_clip(mean_color(sent.image), float(sent.seconds))

    def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
        with self._lock:
            self.cancelled.append(job)

    def video_clip(self, image: bytes, prompt: str, seconds: float, *,
                   seed: int | None = None, timeout: float = 1800.0) -> LegacyClip:
        with self._lock:
            index = len(self.clips)
            last_frame = _png((index * 37 % 256, 255 - index * 23 % 256, 128))
            self.clips.append(ClipCall(image=image, prompt=prompt, seconds=seconds,
                                       last_frame=last_frame))
            self.pictures.append(image)
        if self._start_error is not None:
            raise self._start_error
        if self._hold_first and index == 0:
            self.entered.set()
            self.release.wait(WAIT_S)
        if self._clip_error is not None:
            raise self._clip_error
        video = b"this is not an mp4" if self._broken_clips else mp4_clip(
            mean_color(image), round(seconds, 3))
        return LegacyClip(video=video, last_frame=last_frame, seconds=seconds, fps=24,
                          width=CLIP_SIZE[0], height=CLIP_SIZE[1], model="fake-video")


def _status_error(status: int, reason: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://models.invalid:9000/video/films")
    response = httpx.Response(status, json={"detail": reason}, request=request)
    return httpx.HTTPStatusError(reason, request=request, response=response)


def _files_left(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()] if folder.exists() else []


def _outcome(run: Callable[[], object]) -> object:
    try:
        return run()
    except (Cancelled, VideoFailed) as error:
        return error


def _long_edge(image: bytes) -> int:
    with Image.open(io.BytesIO(image)) as picture:
        return max(picture.size)


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(video_module, "POLL_SECONDS", 0.0, raising=False)


@pytest.fixture
def stores(tmp_path) -> VideoStorage:
    return stores_at(tmp_path / "data")


def test_the_planner_is_asked_once_with_each_shot_line_description_and_tags():
    shots = [ShotFacts(photo_id=index + 1, line=line, description=description,
                       tags=(subject, setting))
             for index, (_, description, subject, setting, line) in enumerate(SHOT_FACTS)]
    models = FakeVideoModels()

    prompts = motion_prompts(models, PLANNER, shots)

    assert len(models.planner_calls) == 1
    asked = json.dumps(models.planner_calls[0], ensure_ascii=False)
    for shot in shots:
        for fact in (shot.line, shot.description, *shot.tags):
            assert fact in asked, fact
    assert [prompt.photo_id for prompt in prompts] == [1, 2, 3]


def test_a_failed_planner_call_gives_every_shot_its_template_prompt():
    shots = [ShotFacts(photo_id=index + 1, line=line, description=description,
                       tags=(subject, setting))
             for index, (_, description, subject, setting, line) in enumerate(SHOT_FACTS)]

    class FailingPlanner(FakeVideoModels):
        def text_complete(self, model, messages, *, json_schema=None, **kw) -> str:
            raise _status_error(500, "the planner is down")

    prompts = motion_prompts(FailingPlanner(), PLANNER, shots)

    assert [(prompt.photo_id, prompt.source) for prompt in prompts] == [
        (1, "template"), (2, "template"), (3, "template")]
    for prompt, shot in zip(prompts, shots, strict=True):
        text = prompt.prompt.lower()
        for fact in (shot.line, shot.description, *shot.tags):
            assert fact.lower() in text, (fact, prompt.prompt)


def test_the_template_prompt_holds_the_line_the_description_and_the_tags():
    facts = ShotFacts(photo_id=7, line="We swam until dark.",
                      description="Two children jumping off a wooden jetty",
                      tags=("children", "lake"))

    prompt = template_prompt(facts).lower()

    for fact in (facts.line, facts.description, *facts.tags):
        assert fact.lower() in prompt, fact




def _previous_video_kept(conn, stores: VideoStorage, film: Film, previous: int,
                         kept_files: list[str]) -> None:
    kept = film_video(conn, OWNER, film.group_id, LANGUAGE)
    assert kept is not None and kept.id == previous
    assert conn.execute("SELECT count(*) FROM videos WHERE status = 'ready'").fetchone()[0] == 1
    assert sorted(stores.videos.iter_keys()) == kept_files


def _build(conn, models: FakeVideoModels, stores: VideoStorage, film: Film, workdir: Path,
           **options) -> object:
    return _outcome(lambda: build_video(conn, models, stores, OWNER, film.group_id,
                                        language=LANGUAGE, planner_model=PLANNER,
                                        workdir=workdir, **options))


# --- TECH-186 AC1: one anemica film job, one clip per shot, joined as before -----------


def test_a_ready_film_is_one_film_job_whose_clips_are_joined_into_the_video(
        conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    models = FakeVideoModels()

    video_id = _build(conn, models, stores, film, tmp_path / "work")

    assert len(models.films) == 1, models.clips
    (sent,) = models.films
    assert len(sent) == len(film.shots)
    for shot, ready in zip(sent, film.shots, strict=True):
        assert close_color(mean_color(shot.image), ready.color)
        assert ready.description.lower() in shot.prompt.lower(), shot.prompt
    assert [shot.seconds for shot in sent] == DEFAULT_SECONDS_SENT
    assert all(type(shot.seconds) is int for shot in sent)
    assert sorted(models.fetched) == [(JOB, index) for index in range(len(film.shots))]
    assert isinstance(video_id, int), video_id
    video = read_video(conn, OWNER, video_id)
    assert video is not None
    assert (video.status, video.generated, video.title, video.language) == (
        "ready", True, TITLE, LANGUAGE)
    assert video.model == VIDEO_MODEL
    assert video.decisions.get("job") == JOB
    assert "seed" not in video.decisions
    assert abs(video.seconds - film.seconds) <= 0.5
    assert stores.videos.read(video.storage_key)[4:8] == b"ftyp"
    assert stores.videos.read(video.poster_key)[:2] == b"\xff\xd8"
    assert models.clips == []


# --- TECH-186 AC2: every stage of the job is named; the percentage never goes back -----

JOB_STAGES = ("reading the film", "writing the camera directions", "waiting for a GPU",
              "renting a GPU", "starting the video model", "animating the shots",
              "returning the GPU", "fetching the clips", "joining the shots", "saving the video")


def _in_order(seen: list[str], wanted: Sequence[str]) -> bool:
    remaining = iter(seen)
    return all(stage in remaining for stage in wanted)


def test_the_progress_names_every_stage_of_the_film_job_and_never_goes_back(
        conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    models = FakeVideoModels(statuses=(
        job_status("queued", "queued", 0),
        job_status("running", "renting_gpu", 0),
        job_status("running", "starting_comfyui", 0),
        job_status("running", "making_clips", 0),
        job_status("running", "making_clips", 33, ready=(0,)),
        job_status("running", "making_clips", 100, ready=(0, 1, 2)),
        job_status("running", "destroying_gpu", 100, ready=(0, 1, 2)),
        job_status("succeeded", "finished", 100, ready=(0, 1, 2)),
    ))
    reported: list[tuple[str, float]] = []

    video_id = _build(conn, models, stores, film, tmp_path / "work",
                      progress=lambda stage, fraction: reported.append((stage, fraction)))

    stages = [stage for stage, _ in reported]
    assert _in_order(stages, JOB_STAGES), stages
    fractions = [fraction for _, fraction in reported]
    assert fractions == sorted(fractions), reported
    animating = [fraction for stage, fraction in reported if stage == "animating the shots"]
    assert len(set(animating)) >= 3, reported
    assert isinstance(video_id, int), video_id


def test_a_percent_that_goes_back_does_not_move_the_progress_back(conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    models = FakeVideoModels(statuses=(
        job_status("running", "making_clips", 60, ready=(0,)),
        job_status("running", "making_clips", 40, ready=(0,)),
        job_status("succeeded", "finished", 100, ready=(0, 1, 2)),
    ))
    reported: list[tuple[str, float]] = []

    _build(conn, models, stores, film, tmp_path / "work",
           progress=lambda stage, fraction: reported.append((stage, fraction)))

    animating = [fraction for stage, fraction in reported if stage == "animating the shots"]
    assert animating, reported
    assert abs(max(animating) - (0.10 + 0.75 * 0.60)) <= 0.02, animating
    fractions = [fraction for _, fraction in reported]
    assert fractions == sorted(fractions), reported


# --- TECH-186 AC3: Cancel cancels the film job and keeps the previous video ------------


def test_cancel_during_the_film_job_cancels_it_and_keeps_the_previous_video(
        conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    previous = insert_ready_video(conn, stores.videos, owner_id=OWNER, group_id=film.group_id,
                                  title=TITLE)
    kept_files = sorted(stores.videos.iter_keys())
    models = FakeVideoModels(statuses=(job_status("running", "making_clips", 10),))
    workdir = tmp_path / "work"

    outcome = _build(conn, models, stores, film, workdir,
                     cancelled=lambda: bool(models.polls))

    assert isinstance(outcome, Cancelled), outcome
    assert models.cancelled == [JOB]
    assert models.fetched == []
    _previous_video_kept(conn, stores, film, previous, kept_files)
    assert _files_left(workdir) == []


# --- TECH-186 AC4: a failed job is stored with the video service's reason --------------


@pytest.mark.parametrize(("fake_options", "fragments", "gives_up"), [
    pytest.param({"statuses": (job_status("failed", "finished", 0, error=FilmError(
        code="time_cap_reached", message="QA-CAP-MESSAGE")),)},
        ("video service", "time_cap_reached", "QA-CAP-MESSAGE"), False, id="failed-with-code"),
    pytest.param({"start_error": _status_error(502, "QA-KEY-REFUSED")},
                 ("video service", "QA-KEY-REFUSED"), False, id="start-refused"),
    pytest.param({"start_error": _status_error(503, "QA-NOT-SET-UP")},
                 ("video service", "QA-NOT-SET-UP"), False, id="start-not-set-up"),
    pytest.param({"statuses": (_status_error(502, "QA-STATUS-DOWN"),)},
                 ("video service", "QA-STATUS-DOWN"), True, id="status-keeps-failing"),
    pytest.param({"statuses": (job_status("succeeded", "finished", 100, ready=(0, 1)),),
                  "missing_shots": frozenset({2})},
                 ("video service", "clip"), False, id="clip-missing"),
    pytest.param({"statuses": (job_status("cancelled", "finished", 0),)},
                 ("video service", "cancel"), False, id="unasked-cancelled"),
])
def test_a_failed_film_job_is_stored_with_the_video_service_reason(
        conn, stores, tmp_path, fake_options, fragments, gives_up):
    film = make_ready_film(conn, stores)
    previous = insert_ready_video(conn, stores.videos, owner_id=OWNER, group_id=film.group_id,
                                  title=TITLE)
    kept_files = sorted(stores.videos.iter_keys())
    models = FakeVideoModels(**fake_options)
    workdir = tmp_path / "work"

    outcome = _build(conn, models, stores, film, workdir)

    assert isinstance(outcome, VideoFailed), outcome
    attempt = latest_attempt(conn, OWNER, film.group_id, LANGUAGE)
    assert attempt is not None and attempt.status == "failed"
    assert attempt.error == str(outcome)
    for fragment in fragments:
        assert fragment.lower() in attempt.error.lower(), attempt.error
    if gives_up:
        assert models.cancelled == [JOB]
    _previous_video_kept(conn, stores, film, previous, kept_files)
    assert _files_left(workdir) == []


# --- TECH-186 AC8: the running attempt holds the job id, for a restart to cancel -------


def test_the_running_attempt_holds_the_job_id_while_the_job_runs(conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    seen = []
    models = FakeVideoModels(on_poll=lambda: seen.append(
        latest_attempt(conn, OWNER, film.group_id, LANGUAGE)))

    _build(conn, models, stores, film, tmp_path / "work")

    assert seen, "the job was never polled"
    attempt = seen[0]
    assert attempt is not None and attempt.status == "running"
    assert attempt.decisions.get("job") == JOB


# --- TECH-186 AC11: whole seconds, rounded up, from 1 to 30 ----------------------------


@pytest.mark.parametrize(("span", "sent"), [
    pytest.param(5.0, 5, id="whole-seconds"),
    pytest.param(0.4, 1, id="under-one-second"),
    pytest.param(5.1, 6, id="just-over-a-second"),
    pytest.param(42.0, 30, id="over-thirty-seconds"),
])
def test_each_shot_goes_out_as_whole_seconds_from_1_to_30(span, sent):
    timeline = {"seconds": span, "shots": [
        {"photo_id": 31, "at": 0.0, "seconds": span, "transition": "none",
         "transition_seconds": 0.0}]}

    plans = plan_clips(timeline)

    assert [(plan.shot_index, plan.photo_id, plan.seconds) for plan in plans] == [(0, 31, sent)]
    assert type(plans[0].seconds) is int


# --- TECH-186 AC12: large photographs fit anemica's body limit ----------------------


@pytest.mark.parametrize("shots", [
    pytest.param(1, id="one-large-photo"),
    pytest.param(40, id="forty-large-photos"),
])
def test_large_photos_go_out_at_most_832_px_within_the_body_limit(conn, stores, tmp_path, shots):
    film = make_ready_film(conn, stores, seconds=(0.25,) * shots, photo_size=(2400, 1800))
    models = FakeVideoModels(start_error=_status_error(502, "QA-STOP-AFTER-START"))

    _build(conn, models, stores, film, tmp_path / "work")

    assert len(models.films) == 1, len(models.clips)
    (sent,) = models.films
    assert len(sent) == shots
    edges = [_long_edge(shot.image) for shot in sent]
    assert max(edges) <= MAX_EDGE, edges
    body = json.dumps({"shots": [
        {"photo": base64.b64encode(shot.image).decode(), "prompt": shot.prompt,
         "seconds": shot.seconds} for shot in sent]}).encode()
    assert len(body) <= MAX_BODY_BYTES, len(body)


OTHER_OWNER = 2
GROUP = 7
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


@pytest.mark.parametrize("operation", ["exists", "delete"])
def test_obsolete_file_cleanup_failure_keeps_the_committed_replacement_ready(
    conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    stores = stores_at(tmp_path / "data")
    film = make_ready_film(conn, stores, seconds=(CLEANUP_SHOT_S,))
    previous = insert_ready_video(
        conn, stores.videos, owner_id=OWNER, group_id=film.group_id, title="Old video"
    )
    old = read_video(conn, OWNER, previous)
    assert old is not None and old.storage_key and old.poster_key
    obsolete = {old.storage_key, old.poster_key}
    original = getattr(stores.videos, operation)
    refused: list[str] = []

    def cleanup(key: str) -> bool | None:
        if key in obsolete and not refused:
            refused.append(key)
            raise OSError("obsolete file cleanup refused")
        return original(key)

    monkeypatch.setattr(stores.videos, operation, cleanup)
    caplog.set_level(logging.INFO)
    result = None
    failure = None
    try:
        result = build_video(
            conn,
            FakeVideoModels(),
            stores,
            OWNER,
            film.group_id,
            language=LANGUAGE,
            planner_model=PLANNER,
            workdir=tmp_path / "work",
        )
    except VideoFailed as error:
        failure = error

    assert len(refused) == 1 and refused[0] in obsolete
    current = latest_attempt(conn, OWNER, film.group_id, LANGUAGE)
    assert current is not None and current.status == "ready", (current, failure)
    assert failure is None and result == current.id
    assert current.error is None
    assert film_video(conn, OWNER, film.group_id, LANGUAGE) == current
    assert [video.id for video in list_ready_videos(conn, OWNER)] == [current.id]
    assert read_video(conn, OWNER, previous) is None
    assert current.storage_key and stores.videos.read(current.storage_key)[4:8] == b"ftyp"
    assert current.poster_key and stores.videos.read(current.poster_key)[:2] == b"\xff\xd8"
    assert all(not stores.videos.exists(key) for key in obsolete - set(refused))
    assert refused[0] in caplog.text


# --- TECH-276 AC11, AC12: a typed story and its photos become the shots of one film job --

STORY = "The girl waves at the sea\nThe dog runs to the waves"
STORY_LINES = ["The girl waves at the sea", "The dog runs to the waves"]
LONGEST_LINE = "a" * 2000


def _story_outcome(story: str, photos: Sequence[bytes], seconds: int) -> object:
    try:
        return story_shots(story, photos, seconds)
    except StoryRefused as error:
        return error


def test_story_line_n_is_the_prompt_of_photo_n_sent_as_an_upright_jpeg():
    shots = _story_outcome(STORY, [_jpeg(RED), _png(BLUE)], 5)

    assert isinstance(shots, list), shots
    assert [(shot.prompt, shot.seconds) for shot in shots] == [(line, 5) for line in STORY_LINES]
    assert [close_color(mean_color(shot.photo), color)
            for shot, color in zip(shots, (RED, BLUE), strict=True)] == [True, True]
    for shot in shots:
        with Image.open(io.BytesIO(shot.photo)) as picture:
            assert picture.format == "JPEG"


@pytest.mark.parametrize(("story", "photos", "seconds", "prompts"), [
    pytest.param("Waves at the sea", 3, 5, ["Waves at the sea"] * 3, id="one-line-for-every-photo"),
    pytest.param("  first  \n\n   \n second \n", 2, 5, ["first", "second"],
                 id="blank-lines-and-spaces-dropped"),
    pytest.param("Waves", 40, 30, ["Waves"] * 40, id="40-photos-30-seconds"),
    pytest.param(LONGEST_LINE, 1, 1, [LONGEST_LINE], id="2000-characters-1-second"),
])
def test_a_story_at_its_limits_becomes_one_shot_per_photo(story, photos, seconds, prompts):
    shots = _story_outcome(story, [_jpeg(GREEN)] * photos, seconds)

    assert isinstance(shots, list), shots
    assert [shot.prompt for shot in shots] == prompts
    assert {shot.seconds for shot in shots} == {seconds}


def test_a_large_story_photo_goes_out_within_the_video_frame():
    shots = _story_outcome("Waves", [_jpeg(BLUE, (2400, 1800))], 5)

    assert isinstance(shots, list) and len(shots) == 1, shots
    assert _long_edge(shots[0].photo) <= IMAGE_EDGE


@pytest.mark.parametrize(("story", "photos", "seconds"), [
    pytest.param("", 1, 5, id="empty-story"),
    pytest.param(" \n \n", 1, 5, id="blank-story"),
    pytest.param("a" * 2001, 1, 5, id="2001-character-line"),
    pytest.param(STORY, 3, 5, id="two-lines-three-photos"),
    pytest.param("Waves", 0, 5, id="no-photo"),
    pytest.param("Waves", 41, 5, id="41-photos"),
    pytest.param("Waves", 1, 0, id="0-seconds"),
    pytest.param("Waves", 1, 31, id="31-seconds"),
])
def test_a_story_anemica_would_refuse_is_refused_with_a_reason(story, photos, seconds):
    refused = _story_outcome(story, [_jpeg(GREEN)] * photos, seconds)

    assert isinstance(refused, StoryRefused), refused
    assert str(refused).strip()


def test_an_unreadable_story_photo_is_refused_by_its_position():
    refused = _story_outcome(STORY, [_jpeg(RED), b"this is not a photo"], 5)

    assert isinstance(refused, StoryRefused), refused
    assert "photo 2" in str(refused).lower(), refused


# --- TECH-276 AC14: the story video is the clips back to back with a silent track --------


def test_a_story_video_joins_its_clips_in_story_order_with_a_silent_track(
        conn, stores, tmp_path):
    models = FakeVideoModels()
    shots = [StoryShot(photo=_jpeg(RED), prompt=STORY_LINES[0], seconds=1),
             StoryShot(photo=_jpeg(BLUE), prompt=STORY_LINES[1], seconds=1)]

    video_id = _outcome(lambda: build_story_video(conn, models, stores, OWNER, shots,
                                                  language=LANGUAGE, workdir=tmp_path / "work"))

    assert isinstance(video_id, int), video_id
    (sent,) = models.films
    assert [(shot.prompt, shot.seconds) for shot in sent] == [(line, 1) for line in STORY_LINES]
    video = read_video(conn, OWNER, video_id)
    assert video is not None
    assert (video.status, video.group_id, video.title) == ("ready", None, STORY_LINES[0])
    assert video.decisions.get("job") == JOB
    assert video.decisions.get("story") == STORY_LINES
    assert abs(video.seconds - 2.0) <= 0.5, video.seconds
    path = tmp_path / "story.mp4"
    path.write_bytes(stores.videos.read(video.storage_key))
    frames = _frames(path)
    assert _is(_color_at(frames, 0.5), RED), _color_at(frames, 0.5)
    assert _is(_color_at(frames, 1.5), BLUE), _color_at(frames, 1.5)
    probe = _probe(path)
    assert re.search(r"Audio: aac\b", probe), probe
    sound = _audio(path)
    assert sound.size > 0
    assert float(np.max(np.abs(sound))) < 1e-3
