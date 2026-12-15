"""Joining the clips of a generated video with ffmpeg (design §11.2).

Every clip is scaled to 1280×720 at 24 fps (a portrait clip sits centred on a blurred
copy of itself) and placed at its shot's time in the film. `cut` is a hard cut, `dip`
fades through black, and every other transition is a dissolve. The narration plays from
0 s, and the music runs under it at the player's levels, lowered while the voice speaks.
The binary is the one the `imageio-ffmpeg` wheel ships, so no host needs a package.

Times are counted in whole frames, so forty shots do not drift by forty roundings.
"""

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720
OUTPUT_FPS = 24
# The player's mix (web/static/feed-gl.js), so the file sounds like the film.
MUSIC_LEVEL = 0.55
MUSIC_DUCKED = 0.16
AUDIO_RATE = 48000
# Transitions that change everything at once; every other one blends the two shots.
HARD = frozenset({"cut", "none"})
POSTER_WIDTH = 640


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


class StitchFailed(RuntimeError):
    """ffmpeg could not join the clips; the message carries its reason."""


def stitch(job: StitchJob) -> StitchResult:
    """Write the MP4 (H.264 + AAC, index at the front) to `job.out` and a JPEG poster
    to `job.poster`. Raises `StitchFailed` with ffmpeg's reason."""
    if not job.clips:
        raise StitchFailed("there is no clip to join")
    clips = sorted(job.clips, key=lambda clip: clip.at)
    inputs: list[str] = []
    for clip in clips:
        inputs += ["-i", str(clip.path)]
    inputs += ["-i", str(job.narration)]
    if job.music is not None:
        inputs += ["-i", str(job.music)]
    graph = ";".join([*_picture(clips, job.seconds), *_sound(job, len(clips))])
    _run([*inputs, "-filter_complex", graph, "-map", "[picture]", "-map", "[sound]",
          "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
          "-r", str(OUTPUT_FPS), "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
          "-t", f"{_frames(job.seconds) / OUTPUT_FPS:.4f}", str(job.out)])
    _run(["-ss", f"{min(1.0, job.seconds / 3):.3f}", "-i", str(job.out), "-frames:v", "1",
          "-vf", f"scale={POSTER_WIDTH}:-2", "-q:v", "3", str(job.poster)])
    return StitchResult(seconds=_duration(job.out), width=OUTPUT_WIDTH,
                        height=OUTPUT_HEIGHT, bytes=job.out.stat().st_size)


def concat_clips(paths: Sequence[Path], out: Path) -> None:
    """Join the chained clips of one shot end to end, at the first clip's size."""
    width, height = _size(paths[0])
    inputs: list[str] = []
    for path in paths:
        inputs += ["-i", str(path)]
    parts = [f"[{index}:v]fps={OUTPUT_FPS},scale={width}:{height},setsar=1,"
             f"format=yuv420p[p{index}]" for index in range(len(paths))]
    joined = "".join(f"[p{index}]" for index in range(len(paths)))
    graph = ";".join([*parts, f"{joined}concat=n={len(paths)}:v=1:a=0[joined]"])
    _run([*inputs, "-filter_complex", graph, "-map", "[joined]", "-c:v", "libx264",
          "-crf", "14", "-pix_fmt", "yuv420p", str(out)])


def _frames(seconds: float) -> int:
    return max(0, round(seconds * OUTPUT_FPS))


def _blends(clip: PlacedClip) -> bool:
    return clip.transition not in HARD and _frames(clip.transition_seconds) > 0


def _picture(clips: list[PlacedClip], seconds: float) -> list[str]:
    """Each clip fitted to the frame and cut to its length, then the shots chained: a
    blend overlaps the outgoing shot by the transition, a hard cut follows it."""
    start = _frames(clips[0].at)
    filters: list[str] = []
    for index, clip in enumerate(clips):
        if index + 1 < len(clips):
            following = clips[index + 1]
            length = _frames(following.at) - _frames(clip.at)
            if _blends(following):
                length += _frames(following.transition_seconds)
        else:
            length = _frames(seconds) - _frames(clip.at)
        filters.append(
            f"[{index}:v]fps={OUTPUT_FPS},setpts=PTS-STARTPTS,split=2[bg{index}][fg{index}];"
            f"[bg{index}]scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={OUTPUT_WIDTH}:{OUTPUT_HEIGHT},boxblur=20:1[blur{index}];"
            f"[fg{index}]scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:force_original_aspect_ratio=decrease"
            f"[fit{index}];"
            f"[blur{index}][fit{index}]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration=3600,trim=end_frame={max(1, length)},"
            f"setpts=PTS-STARTPTS,settb=1/{OUTPUT_FPS}[shot{index}]")
    chained = "shot0"
    for index, clip in enumerate(clips[1:], start=1):
        joined = f"chain{index}"
        if _blends(clip):
            kind = "fadeblack" if clip.transition == "dip" else "fade"
            filters.append(
                f"[{chained}][shot{index}]xfade=transition={kind}"
                f":duration={_frames(clip.transition_seconds) / OUTPUT_FPS:.4f}"
                f":offset={(_frames(clip.at) - start) / OUTPUT_FPS:.4f}[{joined}]")
        else:
            # concat answers in microseconds; the next xfade needs both inputs at 1/24.
            filters.append(f"[{chained}][shot{index}]concat=n=2:v=1:a=0,"
                           f"settb=1/{OUTPUT_FPS}[{joined}]")
        chained = joined
    lead = (f",tpad=start_duration={start / OUTPUT_FPS:.4f}:color=black" if start else "")
    filters.append(f"[{chained}]settb=1/{OUTPUT_FPS}{lead}[picture]")
    return filters


def _sound(job: StitchJob, narration_input: int) -> list[str]:
    seconds = f"{_frames(job.seconds) / OUTPUT_FPS:.4f}"
    stereo = f"aresample={AUDIO_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    voice = f"[{narration_input}:a]{stereo},apad,atrim=0:{seconds}[voice]"
    if job.music is None:
        return [voice, "[voice]anull[sound]"]
    spans = "+".join(f"between(t,{start:.3f},{end:.3f})" for start, end in job.voice_spans)
    level = (f"'if(gt({spans},0),{MUSIC_DUCKED},{MUSIC_LEVEL})'" if spans
             else str(MUSIC_LEVEL))
    music = (f"[{narration_input + 1}:a]{stereo},volume={level}:eval=frame,apad,"
             f"atrim=0:{seconds}[music]")
    return [voice, music,
            "[voice][music]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[sound]"]


def _run(arguments: list[str]) -> None:
    import imageio_ffmpeg

    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *arguments],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise StitchFailed(f"ffmpeg could not join the clips: {done.stderr.strip()[-600:]}")


def _probe(path: Path) -> str:
    import imageio_ffmpeg

    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, check=False).stderr


def _duration(path: Path) -> float:
    found = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", _probe(path))
    if found is None:
        raise StitchFailed(f"ffmpeg wrote no readable video to {path.name}")
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _size(path: Path) -> tuple[int, int]:
    found = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", _probe(path))
    if found is None:
        raise StitchFailed(f"ffmpeg cannot read the clip {path.name}")
    return int(found.group(1)), int(found.group(2))
