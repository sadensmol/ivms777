"""TECH-85 and TECH-186: making a video from a ready film (`feed/video.py`,
`feed/motion.py`, design §11.2).

The models client is a fake at its real contract: the film job answers a real MP4 per
shot made with the `imageio-ffmpeg` binary, so the real stitch runs. The helpers at the
top are shared with `tests/test_web_video_qa.py` and the other video test files.
"""

import base64
import functools
import io
import json
import math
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

from albums.memory_store import Memory, replace_memories
from feed import video as video_module
from feed.build import Cancelled
from feed.director import Edit, Move, Shot
from feed.motion import ShotFacts, motion_prompts, template_prompt
from feed.store import Presentation, save_presentation
from feed.video import VideoFailed, VideoStorage, build_video, plan_clips
from feed.video_store import film_video, latest_attempt, read_video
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
CLIP_SIZE = (64, 48)
VOICE_RATE = 24000
MUSIC_RATE = 44100
JOB = "4f1d2c8e-6a3b-4c51-9d0e-2b7f8a9c1e55"
VIDEO_MODEL = "anemica-wan2.2-i2v"
OFFERED = VideoSpec(offered=True, model=VIDEO_MODEL, reason=None)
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
    poll of that index. `missing_shots` answer 404 for those clips."""

    def __init__(self, *, clip_error: Exception | None = None, broken_clips: bool = False,
                 hold_first: bool = False, planner_answer: str = "not json",
                 spec: VideoSpec = OFFERED,
                 statuses: Sequence[FilmStatus | Exception] = (),
                 start_error: Exception | None = None, hold_poll: int | None = None,
                 missing_shots: frozenset[int] = frozenset(),
                 on_poll: Callable[[], None] | None = None) -> None:
        self.clips: list[ClipCall] = []
        self.pictures: list[bytes] = []
        self.films: list[tuple[FilmShot, ...]] = []
        self.polls: list[str] = []
        self.fetched: list[tuple[str, int]] = []
        self.cancelled: list[str] = []
        self.planner_calls: list[list[dict]] = []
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
        self._lock = threading.Lock()

    def text_complete(self, model, messages, *, json_schema=None, **kw) -> str:
        with self._lock:
            self.planner_calls.append(list(messages))
        return self._planner_answer

    def video_spec(self, *, timeout: float = 3.0) -> VideoSpec:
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


def test_a_cancel_whose_film_job_cancel_fails_still_drops_the_attempt(conn, stores, tmp_path):
    # A failed cancel call must not turn the user's Cancel into a stored failure.
    class CancelFails(FakeVideoModels):
        def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
            super().cancel_film(job, timeout=timeout)
            raise _status_error(502, "QA-CANCEL-DOWN")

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
