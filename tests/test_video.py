"""Generated videos (design §6, §11.2): planning clips from a ready film, the models calls,
stitching one MP4, storing and replacing a video, and keeping videos out of the photo
library. The models client is a fake at its real contract: `video_clip` answers a real
MP4 made with the `imageio-ffmpeg` binary, so the real stitch runs."""

import io
import json
import logging
import math
import re
import sqlite3
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from albums.memory_store import Memory, current_signature, replace_memories
from feed.build import Cancelled
from feed.director import Edit, Move, Shot
from feed.motion import ShotFacts, motion_prompts, template_prompt
from feed.stitch import PlacedClip, StitchFailed, StitchJob, stitch
from feed.store import Presentation, save_presentation
from feed.video import CLIP_SECONDS, VideoFailed, VideoStorage, build_video, plan_clips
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
from inference.models_client import VideoClip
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
LONG_SHOT_S = CLIP_SECONDS + 1.0
NOW = "2026-01-01T00:00:00"
CLEANUP_SHOT_S = 0.25
CLIP_SIZE = (64, 48)
VOICE_RATE = 24000
MUSIC_RATE = 44100


@dataclass(frozen=True, slots=True, kw_only=True)
class FilmShot:
    photo_id: int
    color: tuple[int, int, int]
    description: str
    subject: str
    setting: str
    line: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Film:
    group_id: int
    shots: tuple[FilmShot, ...]
    seconds: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipCall:
    image: bytes
    prompt: str
    seconds: float
    last_frame: bytes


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
                    title: str = TITLE) -> Film:
    """One memory of the owner with a READY English film: its photos (originals and
    thumbs stored, described and tagged), the timeline, the narration and the music."""
    shots: list[FilmShot] = []
    for index in range(len(seconds)):
        color, description, subject, setting, line = SHOT_FACTS[index % len(SHOT_FACTS)]
        color = colors[index] if colors else color
        content_hash = f"qa-o{owner_id}-s{index}-{color[0]}-{color[1]}-{color[2]}"
        thumb_key = f"{content_hash}.jpg"
        photo_id = add_photo(conn, owner_id=owner_id, content_hash=content_hash,
                             thumb_key=thumb_key, width=320, height=240,
                             ai_title=subject, ai_description=description,
                             shot_at=f"2025-07-12T1{index}:00:00")
        stores.originals.write(content_key(content_hash, ".jpg"), _jpeg(color))
        stores.derived.write(thumb_key, _jpeg(color, (160, 120)))
        _tag(conn, photo_id, "subject", subject)
        _tag(conn, photo_id, "setting", setting)
        shots.append(FilmShot(photo_id=photo_id, color=color, description=description,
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
                   error: str | None = None, language: str = LANGUAGE) -> int:
    cursor = conn.execute(
        "INSERT INTO videos(owner_id, group_id, language, title, generated, status, error,"
        " created_at, updated_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)",
        (owner_id, group_id, language, TITLE, status, error, NOW, NOW))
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


class FakeVideoModels:
    """The two calls a video job makes: the planner (`text_complete`) and `video_clip`.

    `hold_first` keeps the first clip call open until `release` is set, so a test can
    look at a running job. Every clip answers a unique last frame."""

    def __init__(self, *, clip_error: Exception | None = None, broken_clips: bool = False,
                 hold_first: bool = False, planner_answer: str = "not json") -> None:
        self.clips: list[ClipCall] = []
        self.planner_calls: list[list[dict]] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self._clip_error = clip_error
        self._broken_clips = broken_clips
        self._hold_first = hold_first
        self._planner_answer = planner_answer
        self._lock = threading.Lock()

    def text_complete(self, model, messages, *, json_schema=None, **kw) -> str:
        with self._lock:
            self.planner_calls.append(list(messages))
        return self._planner_answer

    def video_clip(self, image: bytes, prompt: str, seconds: float, *,
                   seed: int | None = None, timeout: float = 1800.0) -> VideoClip:
        with self._lock:
            index = len(self.clips)
            last_frame = _png((index * 37 % 256, 255 - index * 23 % 256, 128))
            self.clips.append(ClipCall(image=image, prompt=prompt, seconds=seconds,
                                       last_frame=last_frame))
        if self._hold_first and index == 0:
            self.entered.set()
            self.release.wait(WAIT_S)
        if self._clip_error is not None:
            raise self._clip_error
        video = b"this is not an mp4" if self._broken_clips else mp4_clip(
            mean_color(image), round(seconds, 3))
        return VideoClip(video=video, last_frame=last_frame, seconds=seconds, fps=24,
                         width=CLIP_SIZE[0], height=CLIP_SIZE[1], model="fake-video")


def _status_error(status: int, reason: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://models.invalid:9000/video/clip")
    response = httpx.Response(status, json={"detail": reason}, request=request)
    return httpx.HTTPStatusError(reason, request=request, response=response)


def _files_left(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()] if folder.exists() else []


@pytest.fixture
def stores(tmp_path) -> VideoStorage:
    return stores_at(tmp_path / "data")


def test_a_long_shot_is_planned_as_a_chain_of_clips():
    edit = Edit(shots=(
        Shot(photo_id=11, seconds=SHORT_SHOT_S, move=Move(1, 1, 0, 0, 0, 0, "linear"),
             transition="none", transition_seconds=0.0, grade="neutral", line="a",
             hero=False, at=0.0),
        Shot(photo_id=12, seconds=2 * CLIP_SECONDS + 1.0, move=Move(1, 1, 0, 0, 0, 0, "linear"),
             transition="cut", transition_seconds=0.0, grade="neutral", line="b",
             hero=False, at=SHORT_SHOT_S),
    ), grade="neutral")

    plans = plan_clips(edit.as_dict())

    assert [(plan.shot_index, plan.photo_id, plan.chained) for plan in plans] == [
        (0, 11, False), (1, 12, False), (1, 12, True), (1, 12, True)]
    assert all(0 < plan.seconds <= CLIP_SECONDS + 1e-6 for plan in plans)
    assert sum(plan.seconds for plan in plans if plan.shot_index == 1) >= 2 * CLIP_SECONDS + 1.0 - 0.05


def test_a_shot_exactly_one_clip_long_is_not_chained():
    edit = Edit(shots=(
        Shot(photo_id=21, seconds=CLIP_SECONDS, move=Move(1, 1, 0, 0, 0, 0, "linear"),
             transition="none", transition_seconds=0.0, grade="neutral", line="a",
             hero=False, at=0.0),
    ), grade="neutral")

    plans = plan_clips(edit.as_dict())

    assert [(plan.photo_id, plan.chained) for plan in plans] == [(21, False)]


def test_every_shot_is_animated_and_a_chained_clip_starts_on_the_last_frame(conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    models = FakeVideoModels()

    video_id = build_video(conn, models, stores, OWNER, film.group_id, language=LANGUAGE,
                           planner_model=PLANNER, workdir=tmp_path / "work")

    assert isinstance(video_id, int)
    calls = models.clips
    assert len(calls) == 4, [round(call.seconds, 2) for call in calls]
    first, long_start, long_chained, last = calls
    assert close_color(mean_color(first.image), film.shots[0].color)
    assert close_color(mean_color(long_start.image), film.shots[1].color)
    assert long_chained.image == long_start.last_frame
    assert close_color(mean_color(last.image), film.shots[2].color)
    assert long_start.seconds + long_chained.seconds >= LONG_SHOT_S - 0.05
    # The planner answered nothing usable, so every prompt is the template of its shot.
    for call, shot in ((first, film.shots[0]), (long_start, film.shots[1]),
                       (last, film.shots[2])):
        assert shot.description.lower() in call.prompt.lower(), call.prompt
    video = read_video(conn, OWNER, video_id)
    assert video is not None
    assert (video.status, video.generated, video.title, video.language) == (
        "ready", True, TITLE, LANGUAGE)
    assert abs(video.seconds - film.seconds) <= 0.5
    assert stores.videos.read(video.storage_key)[4:8] == b"ftyp"
    assert stores.videos.read(video.poster_key)[:2] == b"\xff\xd8"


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


def test_cancel_stops_at_the_next_clip_and_keeps_the_previous_video(conn, stores, tmp_path):
    film = make_ready_film(conn, stores)
    previous = insert_ready_video(conn, stores.videos, owner_id=OWNER, group_id=film.group_id,
                                  title=TITLE)
    kept_files = sorted(stores.videos.iter_keys())
    models = FakeVideoModels()
    workdir = tmp_path / "work"

    with pytest.raises(Cancelled):
        build_video(conn, models, stores, OWNER, film.group_id, language=LANGUAGE,
                    planner_model=PLANNER, cancelled=lambda: len(models.clips) >= 1,
                    workdir=workdir)

    assert len(models.clips) == 1
    kept = film_video(conn, OWNER, film.group_id, LANGUAGE)
    assert kept is not None and kept.id == previous
    assert conn.execute("SELECT count(*) FROM videos WHERE status = 'ready'").fetchone()[0] == 1
    assert sorted(stores.videos.iter_keys()) == kept_files
    assert _files_left(workdir) == []


@pytest.mark.parametrize(("clip_error", "broken_clips"), [
    pytest.param(_status_error(500, "the clip call failed"), False, id="clip-call-fails"),
    pytest.param(_status_error(503, "no video model on this profile"), False, id="no-video-model"),
    pytest.param(None, True, id="ffmpeg-fails"),
])
def test_a_failed_video_adds_no_item_records_the_reason_and_keeps_the_previous_one(
        conn, stores, tmp_path, clip_error, broken_clips):
    film = make_ready_film(conn, stores)
    previous = insert_ready_video(conn, stores.videos, owner_id=OWNER, group_id=film.group_id,
                                  title=TITLE)
    kept_files = sorted(stores.videos.iter_keys())
    models = FakeVideoModels(clip_error=clip_error, broken_clips=broken_clips)
    workdir = tmp_path / "work"

    with pytest.raises(VideoFailed) as failure:
        build_video(conn, models, stores, OWNER, film.group_id, language=LANGUAGE,
                    planner_model=PLANNER, workdir=workdir)

    assert str(failure.value)
    attempt = latest_attempt(conn, OWNER, film.group_id, LANGUAGE)
    assert attempt is not None
    assert attempt.status == "failed"
    assert attempt.error
    kept = film_video(conn, OWNER, film.group_id, LANGUAGE)
    assert kept is not None and kept.id == previous
    assert conn.execute("SELECT count(*) FROM videos WHERE status = 'ready'").fetchone()[0] == 1
    assert sorted(stores.videos.iter_keys()) == kept_files
    assert _files_left(workdir) == []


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
