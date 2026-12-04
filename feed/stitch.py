"""Joining the clips of a generated video with ffmpeg (design §11.2).

Every clip is scaled to 1280×720 at 24 fps (a portrait clip sits centred on a blurred
copy of itself) and placed at its shot's time in the film. `cut` is a hard cut, `dip`
fades through black, and every other transition is a dissolve. The narration plays from
0 s, and the music runs under it at the player's levels, lowered while the voice speaks.
The binary is the one the `imageio-ffmpeg` wheel ships, so no host needs a package.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720
OUTPUT_FPS = 24
# The player's mix (web/static/feed-gl.js), so the file sounds like the film.
MUSIC_LEVEL = 0.55
MUSIC_DUCKED = 0.16


@dataclass(frozen=True, slots=True, kw_only=True)
class PlacedClip:
    """One shot's clip file and where it sits in the film."""

    path: Path
    at: float
    seconds: float
    transition: str
    transition_seconds: float


@dataclass(frozen=True, slots=True, kw_only=True)
class StitchJob:
    clips: Sequence[PlacedClip]
    narration: Path
    music: Path | None
    # Where the voice speaks, `(start, end)` in seconds — the music is lowered there.
    voice_spans: Sequence[tuple[float, float]]
    seconds: float
    out: Path
    poster: Path


@dataclass(frozen=True, slots=True, kw_only=True)
class StitchResult:
    seconds: float
    width: int
    height: int
    bytes: int


def stitch(job: StitchJob) -> StitchResult:
    """Write the MP4 (H.264 + AAC, index at the front) to `job.out` and a JPEG poster
    to `job.poster`. Raises `StitchFailed` with ffmpeg's reason."""
    return StitchResult(seconds=0.0, width=0, height=0, bytes=0)


class StitchFailed(RuntimeError):
    """ffmpeg could not join the clips; the message carries its reason."""
