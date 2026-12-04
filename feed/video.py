"""Making a real video from a ready memory film (design §11.2).

Runs OFFLINE, on a background thread, from the film already stored for that memory and
language: its shots, their times and transitions, the story line under each shot, the
narration and the music. Every shot is animated by the video model in the `models`
service, as one clip or as a chain of clips where each one starts on the last frame of
the one before. ffmpeg joins them (`feed/stitch.py`) and the result is saved to the
library as a generated video (`feed/video_store.py`).
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from storage.base import Storage

# The longest clip asked of the model in one call, in seconds. A longer shot is a chain.
CLIP_SECONDS = 4.0

# Every stage is named for what it is making, with its share of a whole run.
STAGES: tuple[tuple[str, float], ...] = (
    ("reading the film", 0.02),
    ("writing the camera directions", 0.05),
    ("animating the shots", 0.90),
    ("joining the shots", 0.95),
    ("adding the voice and music", 0.98),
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
    """The model calls for a film's timeline, in shot order."""
    return []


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
    """
    return None
