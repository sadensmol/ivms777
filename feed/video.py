"""Making a real video from a ready memory film or from a typed story (design §11.2).

Runs OFFLINE, on a background thread, from the film already stored for that memory and
language: its shots, their times and transitions, the story line under each shot, the
narration and the music. Every shot is animated in ONE film job on anemica (Wan 2.2 on a
rented GPU), reached through the `models` service; the job is polled for its stage and
each shot's clip is fetched when it ends. ffmpeg joins them (`feed/stitch.py`) and the
result is saved to the library as a generated video (`feed/video_store.py`). A story
video sends each typed story line as the prompt of its uploaded photo, as typed, and its
clips play back to back over a silent sound track.

No models, no torch, no secret: this module is a thin client (CLAUDE.md § "One model
process").
"""

import hashlib
import io
import logging
import math
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import pillow_heif
from PIL import Image, ImageOps, UnidentifiedImageError

from albums.memory_store import memory_text
from feed.build import Cancelled
from feed.motion import ShotFacts, motion_prompts
from feed.stitch import PlacedClip, StitchFailed, StitchJob, stitch
from feed.store import read_presentation
from feed.video_store import (
    FinishedVideo,
    drop_attempt,
    fail_video,
    finish_video,
    note_job,
    start_story_video,
    start_video,
)
from i18n import UserMessage
from inference.models_client import FilmShot, FilmStatus
from models.catalog import VIDEO_SERVICE
from storage.base import Storage
from storage.keys import content_key

pillow_heif.register_heif_opener()

logger = logging.getLogger(__name__)

# The longest edge of the picture sent: the video service renders at 832×480 (§4.1).
IMAGE_EDGE = max(VIDEO_SERVICE.frame)
# Tags per shot in the motion brief, strongest first.
TAGS_PER_SHOT = 4
# The wait between two polls of the film job, in seconds. Read at each wait.
POLL_SECONDS = 5.0
# A Cancel is noticed within this while the job is polled.
CANCEL_CHECK_SECONDS = 0.5
# Status calls that may fail in a row before the video gives up and cancels the job.
STATUS_ERRORS_TOLERATED = 5

# Every stage is named for what it is making, with its fraction of a whole run when it
# starts. The film job's own stages sit between "writing the camera directions" and
# "fetching the clips"; ffmpeg joins the shots and adds the voice and the music in one
# call.
STAGES: tuple[tuple[str, float], ...] = (
    ("reading the film", 0.02),
    ("writing the camera directions", 0.05),
    ("waiting for a GPU", 0.06),
    ("renting a GPU", 0.08),
    ("starting the video model", 0.10),
    ("animating the shots", 0.10),
    ("returning the GPU", 0.86),
    ("fetching the clips", 0.86),
    ("joining the shots", 0.98),
    ("saving the video", 1.00),
)
# "animating the shots" moves with anemica's percent over this share of the run.
ANIMATING_SHARE = 0.75
# "fetching the clips" moves with every clip fetched, up to this fraction.
FETCHED_TO = 0.92
# The film job's stage → the stage the film page names (`animation.anemica.JobStage`).
JOB_STAGES = {
    "queued": "waiting for a GPU",
    "renting_gpu": "renting a GPU",
    "starting_comfyui": "starting the video model",
    "making_clips": "animating the shots",
    "destroying_gpu": "returning the GPU",
}


STAGES_AT = dict(STAGES)
# A story video's title is its first line, cut to this.
STORY_TITLE_CHARS = 60


class VideoFailed(RuntimeError):
    """The video could not be made; the message is the reason the film page shows."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipPlan:
    """One shot of the film job: its photograph and its length in whole seconds."""

    shot_index: int
    photo_id: int
    seconds: int


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoStorage:
    audio: Storage      # the film's narration and music WAVs
    originals: Storage  # the photographs to animate
    derived: Storage    # their thumbnails
    videos: Storage     # where the MP4 and its poster are written


@dataclass(frozen=True, slots=True, kw_only=True)
class StoryShot:
    """One shot of a story video: an upright JPEG, its story line and its whole seconds."""

    photo: bytes
    prompt: str
    seconds: int


class StoryRefused(UserMessage):
    """A story or photos the video service would refuse; the message is the reason the
    story page shows."""


def story_shots(story: str, photos: Sequence[bytes], seconds: int) -> list[StoryShot]:
    """The shots of a typed story (§11.2): story line n with photo n, or the one line with
    every photo. Raises `StoryRefused` with the reason."""
    prompts = story_prompts(story, len(photos), seconds)
    return [StoryShot(photo=story_photo(data, number), prompt=prompt, seconds=seconds)
            for number, (data, prompt) in enumerate(zip(photos, prompts, strict=True), start=1)]


def story_prompts(story: str, photo_count: int, seconds: int) -> list[str]:
    """The prompt of each of `photo_count` photos of a typed story (§11.2), checked before
    any photo is read. Raises `StoryRefused` with the reason."""
    lines = [line.strip() for line in story.splitlines() if line.strip()]
    if not lines:
        raise StoryRefused("Type the story: one line for each photo, or one line for all.")
    for number, line in enumerate(lines, start=1):
        if len(line) > VIDEO_SERVICE.max_prompt_chars:
            raise StoryRefused("Line {number} of the story is longer than {limit} characters.",
                               number=number, limit=VIDEO_SERVICE.max_prompt_chars)
    if not photo_count:
        raise StoryRefused("Add at least one photo.")
    if photo_count > VIDEO_SERVICE.max_shots:
        raise StoryRefused("The video service animates at most {limit} photos, and this "
                           "story has {count}.", limit=VIDEO_SERVICE.max_shots,
                           count=photo_count)
    if not VIDEO_SERVICE.min_seconds <= seconds <= VIDEO_SERVICE.max_seconds:
        raise StoryRefused("Each photo plays for {low} to {high} seconds.",
                           low=VIDEO_SERVICE.min_seconds, high=VIDEO_SERVICE.max_seconds)
    if len(lines) != 1 and len(lines) != photo_count:
        raise StoryRefused("The story has {lines} lines and there are {count} photos: write "
                           "one line for each photo, or one line for all.",
                           lines=len(lines), count=photo_count)
    return lines * photo_count if len(lines) == 1 else lines


def story_photo(data: bytes, number: int) -> bytes:
    """Photo `number` of a story as the upright, shrunk JPEG the video service gets.
    Raises `StoryRefused` when it cannot be read as a picture."""
    try:
        return _upright_jpeg(data)
    except (OSError, Image.DecompressionBombError) as exc:
        raise StoryRefused("Photo {number} cannot be read as a picture.",
                           number=number) from exc


def build_story_video(
    conn: sqlite3.Connection,
    client,
    stores: VideoStorage,
    owner_id: int,
    shots: Sequence[StoryShot],
    *,
    language: str,
    progress=None,
    cancelled=None,
    workdir: Path | None = None,
) -> int | None:
    """Make, store and record the video of a typed story (§11.2). Returns the id of the
    ready `videos` row. Progress, Cancel and failures behave as in `build_video`."""
    reached = [0.0]

    def step(stage: str, fraction: float | None = None) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled(stage)
        reached[0] = max(reached[0], STAGES_AT[stage] if fraction is None else fraction)
        if progress is not None:
            progress(stage, reached[0])

    step("waiting for a GPU")
    video_id = start_story_video(conn, owner_id, language,
                                 shots[0].prompt[:STORY_TITLE_CHARS] if shots else "")
    logger.info("story video %s of owner %s started: %d shots", video_id, owner_id, len(shots))
    folder = workdir or Path(tempfile.mkdtemp(prefix="ivms777-story-"))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        finished = _make_story(conn, client, stores, video_id, shots, step, cancelled, folder)
        finish_video(conn, stores.videos, video_id, finished)
    except Cancelled:
        drop_attempt(conn, video_id)
        logger.info("story video %s cancelled", video_id)
        raise
    except Exception as exc:
        reason = _reason(exc)
        fail_video(conn, video_id, reason)
        logger.error("story video %s failed: %s", video_id, reason)
        raise VideoFailed(reason) from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    logger.info("story video %s saved: %.1f s, %d bytes", video_id, finished.seconds,
                finished.bytes)
    return video_id


def _make_story(conn: sqlite3.Connection, client, stores: VideoStorage, video_id: int,
                shots: Sequence[StoryShot], step, cancelled, folder: Path) -> FinishedVideo:
    if not shots:
        raise VideoFailed("This story has no photo to animate.")
    job = client.start_film([FilmShot(image=shot.photo, prompt=shot.prompt,
                                      seconds=shot.seconds) for shot in shots])
    note_job(conn, video_id, job)
    logger.info("story video %s: film job %s started, %d shots", video_id, job, len(shots))
    paths = _run_job(client, job, len(shots), step, cancelled, folder)

    step("joining the shots")
    placed, at = [], 0
    for path, shot in zip(paths, shots, strict=True):
        placed.append(PlacedClip(path=path, at=float(at), seconds=float(shot.seconds),
                                 transition="cut", transition_seconds=0.0))
        at += shot.seconds
    out, poster = folder / "video.mp4", folder / "poster.jpg"
    made = stitch(StitchJob(clips=placed, narration=None, music=None, voice_spans=[],
                            seconds=float(at), out=out, poster=poster))

    step("saving the video")
    data, picture = out.read_bytes(), poster.read_bytes()
    storage_key = content_key(hashlib.sha256(data).hexdigest(), ".mp4")
    poster_key = content_key(hashlib.sha256(picture).hexdigest(), ".jpg")
    stores.videos.write(storage_key, data)
    stores.videos.write(poster_key, picture)
    return FinishedVideo(
        storage_key=storage_key, poster_key=poster_key, seconds=made.seconds,
        width=made.width, height=made.height, bytes=made.bytes, model=VIDEO_SERVICE.key,
        decisions={
            "job": job,
            "story": [shot.prompt for shot in shots],
            "clips": [{"shot": index, "seconds": shot.seconds}
                      for index, shot in enumerate(shots)],
        })


def plan_clips(timeline: dict) -> list[ClipPlan]:
    """The shots of the film job for a film's timeline, in shot order.

    A shot's clip covers its hold plus the blend into the next shot, which shows both,
    rounded up to whole seconds within the video service's 1 to 30 (§4.1). The stitch
    trims a longer clip to its slot and holds the last frame of a shorter one."""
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
        seconds = min(VIDEO_SERVICE.max_seconds,
                      max(VIDEO_SERVICE.min_seconds, math.ceil(span - 1e-9)))
        plans.append(ClipPlan(shot_index=index, photo_id=int(shot["photo_id"]),
                              seconds=seconds))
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

    `progress(stage, fraction)` is called as each stage starts and as the film job
    moves; the fraction never goes back. `cancelled()` is checked between stages and
    while the job runs, and raises `feed.build.Cancelled`. A failure raises `VideoFailed`
    after the attempt is stored as failed. A Cancel, or a failure while the job still
    runs, cancels the film job. Either way no ready row is written, the previous video
    stays and the temporary files in `workdir` are removed. Raises `LookupError` when
    `group_id` is not this owner's memory.
    """
    stages = dict(STAGES)
    reached = [0.0]

    def step(stage: str, fraction: float | None = None) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled(stage)
        reached[0] = max(reached[0], stages[stage] if fraction is None else fraction)
        if progress is not None:
            progress(stage, reached[0])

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
        finished = _make(conn, client, stores, owner_id, group_id, video_id, language,
                         planner_model, step, cancelled, folder)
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


def _make(conn, client, stores: VideoStorage, owner_id: int, group_id: int, video_id: int,
          language: str, planner_model: str, step, cancelled, folder: Path) -> FinishedVideo:
    film = read_presentation(conn, group_id, language)
    if film is None or film.status != "ready" or film.narration_key is None:
        raise VideoFailed("This film is not ready. Prepare it first, then make its video.")
    timeline = film.timeline
    shots = sorted(timeline.get("shots") or [], key=lambda shot: float(shot.get("at") or 0.0))
    if not shots:
        raise VideoFailed("This film has no shots to animate.")
    if len(shots) > VIDEO_SERVICE.max_shots:
        raise VideoFailed(f"The video service animates at most {VIDEO_SERVICE.max_shots} "
                          f"shots, and this film has {len(shots)}.")
    seconds = float(timeline.get("seconds") or 0.0)

    step("writing the camera directions")
    facts = _shot_facts(conn, owner_id, shots, timeline.get("passages") or [])
    prompts = motion_prompts(client, planner_model, facts)
    plans = plan_clips(timeline)
    job = client.start_film([
        FilmShot(image=_picture(conn, stores, owner_id, plan.photo_id),
                 prompt=prompts[plan.shot_index].prompt[:VIDEO_SERVICE.max_prompt_chars],
                 seconds=plan.seconds) for plan in plans])
    note_job(conn, video_id, job)
    logger.info("video %s: film job %s started, %d shots", video_id, job, len(plans))
    paths = _run_job(client, job, len(plans), step, cancelled, folder)

    step("joining the shots")
    placed = [PlacedClip(
        path=paths[index], at=float(shot.get("at") or 0.0),
        seconds=float(shot.get("seconds") or 0.0),
        transition=str(shot.get("transition") or "dissolve"),
        transition_seconds=float(shot.get("transition_seconds") or 0.0))
        for index, shot in enumerate(shots)]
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
        width=made.width, height=made.height, bytes=made.bytes, model=VIDEO_SERVICE.key,
        decisions={
            "job": job,
            "prompts": [{"photo_id": prompt.photo_id, "prompt": prompt.prompt,
                         "source": prompt.source} for prompt in prompts],
            "clips": [{"shot": plan.shot_index, "seconds": plan.seconds} for plan in plans],
        })


def _run_job(client, job: str, shots: int, step, cancelled, folder: Path) -> list[Path]:
    """Poll the film job to its end, naming its stage, then fetch every shot's clip into
    `folder`. A Cancel, or a failure while the job still runs, cancels the job."""
    live = True
    try:
        status = _poll(client, job, step, cancelled)
        live = False
        if status.status == "failed":
            error = status.error
            raise VideoFailed(
                f"The video service failed ({error.code}): {error.message}" if error else
                "The video service failed the job without a reason")
        if status.status == "cancelled":
            raise VideoFailed("The video service cancelled the job")
        paths = []
        for shot in range(shots):
            step("fetching the clips", STAGES_AT["fetching the clips"]
                 + (FETCHED_TO - STAGES_AT["fetching the clips"]) * shot / shots)
            if shot not in status.shots_ready:
                raise VideoFailed(f"The video service saved no clip for shot {shot + 1}")
            try:
                data = client.film_clip(job, shot)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    raise VideoFailed(
                        f"The video service saved no clip for shot {shot + 1}") from exc
                raise
            path = folder / f"shot-{shot:03d}.mp4"
            path.write_bytes(data)
            paths.append(path)
        return paths
    except BaseException:
        if live:
            _cancel_job(client, job)
        raise


def _poll(client, job: str, step, cancelled) -> FilmStatus:
    """The film job's status once it has ended, reporting each stage on the way."""
    errors = 0
    while True:
        try:
            status = client.film_status(job)
            errors = 0
        except httpx.HTTPError:
            errors += 1
            if errors > STATUS_ERRORS_TOLERATED:
                raise
            logger.warning("film job %s: status call %d failed in a row", job, errors)
            status = None
        # A Cancel pressed while the call was in flight wins over the answer: the job is
        # cancelled even when it has just ended.
        if cancelled is not None and cancelled():
            raise Cancelled("the film job")
        if status is not None:
            if status.status in ("succeeded", "failed", "cancelled"):
                return status
            stage = JOB_STAGES.get(status.stage)
            if stage == "animating the shots":
                step(stage, STAGES_AT[stage] + ANIMATING_SHARE * status.percent / 100)
            elif stage is not None:
                step(stage)
        _wait(cancelled)


def _wait(cancelled) -> None:
    """Sleep `POLL_SECONDS`, waking to notice a Cancel."""
    deadline = time.monotonic() + POLL_SECONDS
    while True:
        if cancelled is not None and cancelled():
            raise Cancelled("the film job")
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(left, CANCEL_CHECK_SECONDS))


def _cancel_job(client, job: str) -> None:
    """Cancel the film job; a call that fails is logged, so the first failure stays the
    reason. anemica's own caps end a job this could not cancel."""
    try:
        client.cancel_film(job)
        logger.info("film job %s cancelled", job)
    except httpx.HTTPError as exc:
        logger.warning("film job %s could not be cancelled: %s", job, type(exc).__name__)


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
    """The photograph as an upright JPEG no larger than the video service renders: the
    original, else its thumbnail."""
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
        return _upright_jpeg(data)
    except (UnidentifiedImageError, OSError) as exc:
        raise VideoFailed(f"photo {photo_id} of this film cannot be read: {exc}") from exc


def _upright_jpeg(data: bytes) -> bytes:
    """The picture made upright, shrunk to the frame the video service renders and saved as
    JPEG. Raises `OSError` when it cannot be read."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        upright = ImageOps.exif_transpose(image).convert("RGB")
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
        if exc.response.status_code == 401:
            return "The video service refused the anemica token"
        return f"The video service failed ({exc.response.status_code}): {detail or exc}"
    if isinstance(exc, httpx.HTTPError):
        return f"The video service cannot be reached through the models service: {exc}"
    if isinstance(exc, StitchFailed):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"
