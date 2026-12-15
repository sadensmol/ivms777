"""Making a real video from a ready memory film (design §11.2).

Runs OFFLINE, on a background thread, from the film already stored for that memory and
language: its shots, their times and transitions, the story line under each shot, the
narration and the music. Every shot is animated by the video model in the `models`
service, as one clip or as a chain of clips where each one starts on the last frame of
the one before. ffmpeg joins them (`feed/stitch.py`) and the result is saved to the
library as a generated video (`feed/video_store.py`).

No models, no torch: this module is a thin client (CLAUDE.md § "One model process").
"""

import hashlib
import io
import logging
import math
import secrets
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pillow_heif
from PIL import Image, ImageOps, UnidentifiedImageError

from albums.memory_store import memory_text
from feed.build import Cancelled
from feed.motion import ShotFacts, motion_prompts
from feed.stitch import PlacedClip, StitchFailed, StitchJob, concat_clips, stitch
from feed.store import read_presentation
from feed.video_store import (
    FinishedVideo,
    drop_attempt,
    fail_video,
    finish_video,
    start_video,
)
from storage.base import Storage
from storage.keys import content_key

pillow_heif.register_heif_opener()

logger = logging.getLogger(__name__)

# The longest clip asked of the model in one call, in seconds. A longer shot is a chain.
CLIP_SECONDS = 4.0
# The longest edge of the picture sent to the model; it works at 768 px at most.
IMAGE_EDGE = 1024
# Tags per shot in the motion brief, strongest first.
TAGS_PER_SHOT = 4

# Every stage is named for what it is making, with its share of a whole run. ffmpeg
# joins the shots and adds the voice and the music in one call.
STAGES: tuple[tuple[str, float], ...] = (
    ("reading the film", 0.02),
    ("writing the camera directions", 0.05),
    ("animating the shots", 0.92),
    ("joining the shots", 0.98),
    ("saving the video", 1.00),
)


class VideoFailed(RuntimeError):
    """The video could not be made; the message is the reason the film page shows."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipPlan:
    """One model call of one shot: `chained` clips start on the previous clip's last
    frame instead of the photograph."""

    shot_index: int
    photo_id: int
    seconds: float
    chained: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoStorage:
    audio: Storage      # the film's narration and music WAVs
    originals: Storage  # the photographs to animate
    derived: Storage    # their thumbnails
    videos: Storage     # where the MP4 and its poster are written


def plan_clips(timeline: dict, clip_seconds: float = CLIP_SECONDS) -> list[ClipPlan]:
    """The model calls for a film's timeline, in shot order.

    A shot's clip covers its hold plus the blend into the next shot, which shows both. A
    longer span is split evenly, so no clip in the chain is a sliver."""
    shots = sorted(timeline.get("shots") or [], key=lambda shot: float(shot.get("at") or 0.0))
    total = float(timeline.get("seconds") or 0.0)
    plans: list[ClipPlan] = []
    for index, shot in enumerate(shots):
        at = float(shot.get("at") or 0.0)
        if index + 1 < len(shots):
            following = shots[index + 1]
            span = float(following.get("at") or 0.0) - at
            if following.get("transition") not in ("cut", "none"):
                span += float(following.get("transition_seconds") or 0.0)
        else:
            span = max(total - at, float(shot.get("seconds") or 0.0))
        span = max(span, 1.0 / 24)
        parts = max(1, math.ceil(span / clip_seconds - 1e-9))
        plans += [ClipPlan(shot_index=index, photo_id=int(shot["photo_id"]),
                           seconds=span / parts, chained=part > 0) for part in range(parts)]
    return plans


def build_video(
    conn: sqlite3.Connection,
    client,
    stores: VideoStorage,
    owner_id: int,
    group_id: int,
    *,
    language: str,
    planner_model: str,
    progress=None,
    cancelled=None,
    workdir: Path | None = None,
) -> int | None:
    """Make, store and record the video of one ready film. Returns the id of the ready
    `videos` row.

    `progress(stage, fraction)` is called as each stage starts and as clips finish;
    `cancelled()` is checked between clips and raises `feed.build.Cancelled`. A failure
    raises `VideoFailed` after the attempt is stored as failed. Either way no ready row is
    written, the previous video stays and the temporary files in `workdir` are removed.
    Raises `LookupError` when `group_id` is not this owner's memory.
    """
    stages = dict(STAGES)

    def step(stage: str, fraction: float | None = None) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled(stage)
        if progress is not None:
            progress(stage, stages[stage] if fraction is None else fraction)

    if conn.execute("SELECT 1 FROM groups WHERE id = ? AND owner_id = ?",
                    (group_id, owner_id)).fetchone() is None:
        raise LookupError(f"memory {group_id} is not owner {owner_id}'s")
    step("reading the film")
    title = memory_text(conn, group_id, language).title
    video_id = start_video(conn, owner_id, group_id, language, title)
    logger.info("video %s of memory %s (%s) started", video_id, group_id, language)
    folder = workdir or Path(tempfile.mkdtemp(prefix="ivms777-video-"))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        finished = _make(conn, client, stores, owner_id, group_id, language, planner_model,
                         step, folder)
        finish_video(conn, stores.videos, video_id, finished)
    except Cancelled:
        drop_attempt(conn, video_id)
        logger.info("video %s of memory %s (%s) cancelled", video_id, group_id, language)
        raise
    except Exception as exc:
        reason = _reason(exc)
        fail_video(conn, video_id, reason)
        logger.error("video %s of memory %s (%s) failed: %s", video_id, group_id, language,
                     reason)
        raise VideoFailed(reason) from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    logger.info("video %s of memory %s (%s) saved: %.1f s, %d bytes", video_id, group_id,
                language, finished.seconds, finished.bytes)
    return video_id


def _make(conn, client, stores: VideoStorage, owner_id: int, group_id: int, language: str,
          planner_model: str, step, folder: Path) -> FinishedVideo:
    film = read_presentation(conn, group_id, language)
    if film is None or film.status != "ready" or film.narration_key is None:
        raise VideoFailed("This film is not ready. Prepare it first, then make its video.")
    timeline = film.timeline
    shots = sorted(timeline.get("shots") or [], key=lambda shot: float(shot.get("at") or 0.0))
    if not shots:
        raise VideoFailed("This film has no shots to animate.")
    seconds = float(timeline.get("seconds") or 0.0)

    step("writing the camera directions")
    facts = _shot_facts(conn, owner_id, shots, timeline.get("passages") or [])
    prompts = motion_prompts(client, planner_model, facts)

    plans = plan_clips(timeline)
    seed = secrets.randbits(31)
    clip_total = sum(plan.seconds for plan in plans)
    animate_from, animate_to = dict(STAGES)["writing the camera directions"], dict(STAGES)[
        "animating the shots"]
    done_seconds, last_frame, model = 0.0, b"", ""
    parts: dict[int, list[Path]] = {}
    for number, plan in enumerate(plans):
        step("animating the shots",
             animate_from + (animate_to - animate_from) * done_seconds / clip_total)
        image = last_frame if plan.chained else _picture(conn, stores, owner_id, plan.photo_id)
        clip = client.video_clip(image, prompts[plan.shot_index].prompt, plan.seconds,
                                 seed=seed + number)
        path = folder / f"clip-{number:03d}.mp4"
        path.write_bytes(clip.video)
        parts.setdefault(plan.shot_index, []).append(path)
        last_frame, model = clip.last_frame, clip.model
        done_seconds += plan.seconds

    step("joining the shots")
    placed = []
    for index, shot in enumerate(shots):
        paths = parts[index]
        if len(paths) > 1:
            joined = folder / f"shot-{index:03d}.mp4"
            concat_clips(paths, joined)
            paths = [joined]
        placed.append(PlacedClip(
            path=paths[0], at=float(shot.get("at") or 0.0),
            seconds=float(shot.get("seconds") or 0.0),
            transition=str(shot.get("transition") or "dissolve"),
            transition_seconds=float(shot.get("transition_seconds") or 0.0)))
    narration = folder / "narration.wav"
    narration.write_bytes(stores.audio.read(film.narration_key))
    music = None
    if film.music_key and stores.audio.exists(film.music_key):
        music = folder / "music.wav"
        music.write_bytes(stores.audio.read(film.music_key))
    out, poster = folder / "video.mp4", folder / "poster.jpg"
    made = stitch(StitchJob(clips=placed, narration=narration, music=music,
                            voice_spans=_voice_spans(timeline, seconds), seconds=seconds,
                            out=out, poster=poster))

    step("saving the video")
    data, picture = out.read_bytes(), poster.read_bytes()
    storage_key = content_key(hashlib.sha256(data).hexdigest(), ".mp4")
    poster_key = content_key(hashlib.sha256(picture).hexdigest(), ".jpg")
    stores.videos.write(storage_key, data)
    stores.videos.write(poster_key, picture)
    return FinishedVideo(
        storage_key=storage_key, poster_key=poster_key, seconds=made.seconds,
        width=made.width, height=made.height, bytes=made.bytes, model=model,
        decisions={
            "seed": seed,
            "prompts": [{"photo_id": prompt.photo_id, "prompt": prompt.prompt,
                         "source": prompt.source} for prompt in prompts],
            "clips": [{"shot": plan.shot_index, "seconds": round(plan.seconds, 3),
                       "chained": plan.chained} for plan in plans],
        })


def _shot_facts(conn: sqlite3.Connection, owner_id: int, shots: list[dict],
                passages: list[dict]) -> list[ShotFacts]:
    """What the camera directions are written from: the story line under each shot, the
    photograph's description and its strongest tags."""
    ids = [int(shot["photo_id"]) for shot in shots]
    marks = ",".join("?" * len(ids))
    described = {row["id"]: row["ai_description"] or row["caption"] or row["ai_title"] or ""
                 for row in conn.execute(
                     f"SELECT id, ai_description, caption, ai_title FROM photos"
                     f" WHERE owner_id = ? AND id IN ({marks})", (owner_id, *ids))}
    tags: dict[int, list[str]] = {}
    for row in conn.execute(
            f"SELECT pt.photo_id, t.label FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id"
            f" WHERE pt.photo_id IN ({marks}) ORDER BY pt.score DESC, t.label", ids):
        labels = tags.setdefault(row["photo_id"], [])
        if len(labels) < TAGS_PER_SHOT and row["label"] not in labels:
            labels.append(row["label"])
    spoken: dict[int, list[str]] = {}
    for passage in passages:
        if isinstance(passage, dict) and passage.get("photo_id") is not None and passage.get("text"):
            spoken.setdefault(int(passage["photo_id"]), []).append(str(passage["text"]))
    return [
        ShotFacts(photo_id=photo_id,
                  line=str(shot.get("line") or " ".join(spoken.get(photo_id, []))),
                  description=described.get(photo_id, ""),
                  tags=tuple(tags.get(photo_id, [])))
        for photo_id, shot in zip(ids, shots, strict=True)
    ]


def _picture(conn: sqlite3.Connection, stores: VideoStorage, owner_id: int,
             photo_id: int) -> bytes:
    """The photograph as an upright JPEG no larger than the model uses: the original,
    else its thumbnail."""
    row = conn.execute("SELECT storage_key, thumb_key FROM photos WHERE id = ? AND owner_id = ?",
                       (photo_id, owner_id)).fetchone()
    if row is None:
        raise VideoFailed(f"photo {photo_id} of this film is no longer in the library")
    if row["storage_key"] and stores.originals.exists(row["storage_key"]):
        data = stores.originals.read(row["storage_key"])
    elif row["thumb_key"] and stores.derived.exists(row["thumb_key"]):
        data = stores.derived.read(row["thumb_key"])
    else:
        raise VideoFailed(f"photo {photo_id} of this film has no stored picture")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise VideoFailed(f"photo {photo_id} of this film cannot be read: {exc}") from exc
    upright.thumbnail((IMAGE_EDGE, IMAGE_EDGE))
    buffer = io.BytesIO()
    upright.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _voice_spans(timeline: dict, seconds: float) -> list[tuple[float, float]]:
    """Where the narration speaks; with no timed passage, the whole film (the music then
    stays low under a voice whose sentences were not located)."""
    spans = [(float(passage["start"]), float(passage["end"]))
             for passage in timeline.get("passages") or []
             if isinstance(passage, dict) and passage.get("start") is not None
             and passage.get("end") is not None]
    return spans or [(0.0, seconds)]


def _reason(exc: Exception) -> str:
    """The reason a failed video shows on its film page."""
    if isinstance(exc, VideoFailed):
        return str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = None
        return (f"The video model could not make a clip ({exc.response.status_code}): "
                f"{detail or exc}")
    if isinstance(exc, httpx.HTTPError):
        return f"The models service could not be reached: {exc}"
    if isinstance(exc, StitchFailed):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"
