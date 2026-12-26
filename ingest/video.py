"""Camera clips in the uploaded library (design §3.2b, §8): probing, frame sampling and
the browser copy.

Everything here runs the bundled `imageio-ffmpeg` executable as a subprocess. Decoded
frames and encoded video never pass through Python: ffmpeg reads the stored original
from disk and writes its output to temporary files, which are then published into the
derived storage. No model is loaded here; the sampled JPEGs go to the existing models
gateway through the embed and caption stages.
"""

import math
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ingest.jobs import cancel_requested, record_progress, reprocess_one
from ingest.worker import StageCancelled, StageFailedForGood, StageHandler
from storage.base import Storage

CLIP_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})
# The version of the derived files. A change to how they are made bumps it, so new
# keys never mix with files made the old way.
PREPARE_VERSION = 1
MAX_SAMPLES = 12
SECONDS_PER_SAMPLE = 10.0
PLAYBACK_MAX_EDGE = 1280
PLAYBACK_MAX_FPS = 30
FFMPEG_THREADS = 2
PROBE_TIMEOUT_S = 60
FRAME_TIMEOUT_S = 120
# A clip is a camera or phone recording. A container that declares more is refused:
# its declared length would size every later limit.
MAX_CLIP_SECONDS = 3 * 3600
# The largest frame ffmpeg may decode: 8K UHD. A bigger frame is refused before decode,
# so a small file that declares a huge frame cannot take gigabytes of the Jetson memory
# the models service shares.
MAX_FRAME_PIXELS = 7680 * 4320
# A transcode may take a while on the Jetson CPU, but never forever.
TRANSCODE_MIN_TIMEOUT_S = 600
TRANSCODE_SECONDS_PER_CLIP_SECOND = 20
TRANSCODE_MAX_TIMEOUT_S = 12 * 3600
# The browser copy never runs past the declared length plus this margin, and never
# grows past a size far above what CRF 23 at 1280 px and 30 fps writes.
PLAYBACK_EXTRA_SECONDS = 2
PLAYBACK_BASE_BYTES = 64 * 1024 * 1024
PLAYBACK_BYTES_PER_SECOND = 4 * 1024 * 1024

_DURATION = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_VIDEO_STREAM = re.compile(r"Stream #\d+:\d+.*?: Video: .*?(\d{2,5})x(\d{2,5})")
_ROTATION = re.compile(r"rotation of (-?\d+(?:\.\d+)?) degrees", re.IGNORECASE)
_ROTATE_TAG = re.compile(r"^\s*rotate\s*:\s*(-?\d+)\s*$", re.MULTILINE)
_METADATA_LINE = re.compile(r"^\s{4}([^:\s][^:]*?)\s*:\s?(.*)$")
_OUT_TIME_US = re.compile(r"^out_time_us=(\d+)$")

# Capture date and camera tags, best first. Phones write the QuickTime keys; the plain
# `creation_time` is the container's own date, which many cameras also set.
_DATE_TAGS = ("com.apple.quicktime.creationdate", "creation_time", "date")
_CAMERA_TAGS = ("com.apple.quicktime.model", "com.android.model", "model")
_MAKE_TAGS = ("com.apple.quicktime.make", "com.android.manufacturer", "make")
# A container date before this is a zeroed field (1904 or 1970 epoch), not a capture date.
_FIRST_REAL_YEAR = 1971


class UnreadableVideoError(ValueError):
    """The bytes hold no video stream this build can decode."""


class PreparationCancelled(Exception):
    """The owner cancelled the clip while it was being prepared."""


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoMetadata:
    seconds: float = 0.0
    width: int = 0
    height: int = 0
    shot_at: str | None = None
    camera: str | None = None
    rotation: int = 0
    raw: dict[str, str] = field(default_factory=dict)

    def sample_timestamps(self) -> tuple[float, ...]:
        """Midpoints of equal spans, one span per ten seconds, at most twelve."""
        if self.seconds <= 0:
            return ()
        count = min(MAX_SAMPLES, max(1, math.ceil(self.seconds / SECONDS_PER_SAMPLE)))
        return tuple((index + 0.5) * self.seconds / count for index in range(count))

    @property
    def upright_size(self) -> tuple[int, int]:
        """Width and height as the clip is shown, after its display rotation."""
        if self.rotation % 180 == 90:
            return self.height, self.width
        return self.width, self.height


@dataclass(frozen=True, slots=True, kw_only=True)
class SampledFrame:
    index: int
    at_seconds: float
    storage_key: str


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedVideo:
    playback_key: str
    frames: tuple[SampledFrame, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class PrepareParams:
    source: Path
    content_hash: str
    metadata: VideoMetadata
    frame_edge: int
    on_progress: Callable[[float], None] = lambda fraction: None
    should_stop: Callable[[], bool] = lambda: False


def is_clip(rel_path: str) -> bool:
    return PurePosixPath(rel_path).suffix.lower() in CLIP_SUFFIXES


def playback_key(content_hash: str) -> str:
    return f"video/{content_hash}/playback-v{PREPARE_VERSION}.mp4"


def frame_key(content_hash: str, index: int) -> str:
    return f"video/{content_hash}/frame-v{PREPARE_VERSION}-{index}.jpg"


def derived_video_keys(content_hash: str) -> list[str]:
    """Every derived file a clip of these bytes can have, made or not."""
    return [playback_key(content_hash)] + [
        frame_key(content_hash, index) for index in range(MAX_SAMPLES)
    ]


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _input(source: Path) -> list[str]:
    """The input arguments of every ffmpeg call that reads an upload.

    The uploaded bytes are untrusted, so ffmpeg never guesses what they are: the
    QuickTime/MP4 demuxer is forced and only the local-file protocol is allowed. A
    guessed demuxer could read a playlist or a concat script, which opens other local
    files or URLs and turns an upload into a read of the server's disk. The decoder
    refuses a frame larger than `MAX_FRAME_PIXELS`, so decode memory stays bounded.
    """
    return [
        "-protocol_whitelist", "file", "-max_pixels", str(MAX_FRAME_PIXELS),
        "-f", "mov", "-i", f"file:{source}",
    ]


def _container_metadata(report: str) -> dict[str, str]:
    """The container-level `Metadata:` block of `ffmpeg -i`, before the first stream."""
    raw: dict[str, str] = {}
    inside = False
    for line in report.splitlines():
        stripped = line.strip()
        if stripped.startswith(("Stream #", "Duration:")):
            if inside:
                break
            continue
        if stripped == "Metadata:" and line.startswith("  ") and not line.startswith("    "):
            inside = True
            continue
        if inside:
            match = _METADATA_LINE.match(line)
            if match is None:
                break
            raw[match.group(1).strip()] = match.group(2).strip()
    return raw


def _first(raw: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = raw.get(name, "").strip()
        if value:
            return value
    return None


def _capture_time(raw: dict[str, str]) -> str | None:
    value = _first(raw, _DATE_TAGS)
    if value is None or len(value) < 19:
        return None
    wall = value[:19].replace(" ", "T")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", wall):
        return None
    if int(wall[:4]) < _FIRST_REAL_YEAR:
        return None
    return wall


def _rotation(report: str) -> int:
    match = _ROTATION.search(report)
    if match is not None:
        return round(float(match.group(1))) % 360
    tag = _ROTATE_TAG.search(report)
    return int(tag.group(1)) % 360 if tag is not None else 0


def probe_video(source: Path) -> VideoMetadata:
    """Duration, size, rotation, capture date and camera of a clip on disk."""
    report = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostdin", *_input(source)],
        capture_output=True, text=True, errors="replace", timeout=PROBE_TIMEOUT_S,
        check=False,
    ).stderr
    stream = _VIDEO_STREAM.search(report)
    if "Input #0" not in report or stream is None:
        raise UnreadableVideoError(f"{source.name}: no video stream")
    duration = _DURATION.search(report)
    seconds = 0.0
    if duration is not None:
        hours, minutes, rest = duration.groups()
        seconds = int(hours) * 3600 + int(minutes) * 60 + float(rest)
    raw = _container_metadata(report)
    camera = _first(raw, _CAMERA_TAGS)
    return VideoMetadata(
        seconds=seconds,
        width=int(stream.group(1)),
        height=int(stream.group(2)),
        shot_at=_capture_time(raw),
        camera=camera,
        rotation=_rotation(report),
        raw=raw,
    )


def check_length(source: Path, metadata: VideoMetadata) -> None:
    """Refuse a clip with no duration or size, a frame larger than `MAX_FRAME_PIXELS`,
    or one longer than `MAX_CLIP_SECONDS`."""
    if metadata.seconds <= 0 or metadata.width <= 0 or metadata.height <= 0:
        raise UnreadableVideoError(f"{source.name}: no duration or size")
    if metadata.width * metadata.height > MAX_FRAME_PIXELS:
        raise UnreadableVideoError(
            f"{source.name}: a {metadata.width}x{metadata.height} frame is larger than"
            f" {MAX_FRAME_PIXELS} pixels"
        )
    if metadata.seconds > MAX_CLIP_SECONDS:
        raise UnreadableVideoError(
            f"{source.name}: declares {metadata.seconds:.0f} s, more than {MAX_CLIP_SECONDS} s"
        )


def check_decodable(source: Path, metadata: VideoMetadata) -> None:
    """Decode the first video frame; raise when the clip has none to give."""
    check_length(source, metadata)
    result = subprocess.run(
        [_ffmpeg(), "-v", "error", "-nostdin", "-xerror", "-threads", str(FFMPEG_THREADS),
         *_input(source), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace", timeout=FRAME_TIMEOUT_S,
        check=False,
    )
    if result.returncode != 0:
        raise UnreadableVideoError(f"{source.name}: {result.stderr.strip()[:200]}")


def _fit(edge: int) -> str:
    return (f"scale=w='min({edge},iw)':h='min({edge},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2")


def _sample(source: Path, at_seconds: float, edge: int, target: Path) -> None:
    subprocess.run(
        [_ffmpeg(), "-v", "error", "-nostdin", "-y", "-threads", str(FFMPEG_THREADS),
         "-ss", f"{at_seconds:.3f}", *_input(source), "-map", "0:v:0",
         "-frames:v", "1", "-vf", _fit(edge), "-q:v", "3", "-f", "image2", str(target)],
        capture_output=True, timeout=FRAME_TIMEOUT_S, check=True,
    )
    if not target.is_file() or target.stat().st_size == 0:
        raise UnreadableVideoError(f"{source.name}: no frame at {at_seconds:.1f} s")


def _transcode(params: PrepareParams, target: Path, on_progress: Callable[[float], None]) -> None:
    """The browser copy: H.264 + AAC in a fast-start MP4, upright, at most 1280 px on
    its longer edge and 30 fps, never upscaled, with the source's metadata dropped."""
    seconds = params.metadata.seconds
    command = [
        _ffmpeg(), "-v", "error", "-nostdin", "-y", "-threads", str(FFMPEG_THREADS),
        *_input(params.source), "-map", "0:v:0", "-map", "0:a:0?",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-vf", _fit(PLAYBACK_MAX_EDGE), "-fpsmax", str(PLAYBACK_MAX_FPS),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        "-t", f"{seconds + PLAYBACK_EXTRA_SECONDS:.3f}",
        "-fs", str(PLAYBACK_BASE_BYTES + math.ceil(seconds) * PLAYBACK_BYTES_PER_SECOND),
        "-progress", "pipe:1", "-nostats", "-f", "mp4", str(target),
    ]
    timeout = min(
        TRANSCODE_MAX_TIMEOUT_S,
        max(TRANSCODE_MIN_TIMEOUT_S, seconds * TRANSCODE_SECONDS_PER_CLIP_SECOND),
    )
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    ) as process:
        if process.stdout is None:
            raise RuntimeError("ffmpeg gave no progress pipe")
        # The deadline covers the whole run, the progress read included: a stalled
        # ffmpeg writes no line, so a check inside the loop would never run.
        expired = threading.Event()

        def stop_at_deadline() -> None:
            expired.set()
            process.kill()

        timer = threading.Timer(timeout, stop_at_deadline)
        timer.daemon = True
        timer.start()
        try:
            for line in process.stdout:
                if params.should_stop():
                    process.kill()
                    raise PreparationCancelled()
                match = _OUT_TIME_US.match(line.strip())
                if match is not None and seconds > 0:
                    on_progress(min(1.0, int(match.group(1)) / 1_000_000 / seconds))
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except BaseException:
            process.kill()
            raise
        finally:
            timer.cancel()
    if expired.is_set():
        raise TimeoutError(f"{params.source.name}: transcode passed its {timeout:.0f} s deadline")
    if process.returncode != 0:
        raise RuntimeError(f"{params.source.name}: transcode failed ({process.returncode})")


def prepare_video(params: PrepareParams, derived: Storage) -> PreparedVideo:
    """Make the sampled JPEGs and the browser copy of one clip and publish them.

    The sampled frames come first: the first one is the poster, so the clip shows in
    the grid before its browser copy is ready. Each file is written to a temporary
    directory and published whole, so a crash never leaves a half file under a key.
    """
    timestamps = params.metadata.sample_timestamps()
    frames: list[SampledFrame] = []
    # Sampling is the first fifth of the work, the transcode the rest.
    sample_share = 0.2
    with tempfile.TemporaryDirectory(prefix="ivms-video-") as scratch:
        work = Path(scratch)
        for index, at_seconds in enumerate(timestamps):
            if params.should_stop():
                raise PreparationCancelled()
            image = work / f"frame-{index}.jpg"
            _sample(params.source, at_seconds, params.frame_edge, image)
            key = frame_key(params.content_hash, index)
            derived.write_file(key, image)
            frames.append(SampledFrame(index=index, at_seconds=at_seconds, storage_key=key))
            params.on_progress(sample_share * (index + 1) / len(timestamps))
        copy = work / "playback.mp4"
        _transcode(params, copy, lambda part: params.on_progress(
            sample_share + (1 - sample_share) * part))
        derived.write_file(playback_key(params.content_hash), copy)
    params.on_progress(1.0)
    return PreparedVideo(playback_key=playback_key(params.content_hash), frames=tuple(frames))


def clear_frame_vectors(conn: sqlite3.Connection, photo_id: int) -> None:
    """Virtual tables carry no foreign key: drop a clip's frame vectors by frame id."""
    conn.execute(
        "DELETE FROM video_frame_vec WHERE rowid IN"
        " (SELECT id FROM video_frames WHERE photo_id = ?)",
        (photo_id,),
    )


def _discard_unowned(conn: sqlite3.Connection, derived: Storage, content_hash: str) -> None:
    """Remove derived clip files that no live item of these bytes owns any more."""
    if conn.execute(
        "SELECT 1 FROM photos WHERE content_hash = ? LIMIT 1", (content_hash,)
    ).fetchone() is None:
        for key in derived_video_keys(content_hash):
            derived.delete(key)


def video_prepare_handler(originals: Storage, derived: Storage, frame_edge: int) -> StageHandler:
    """The `video_prepare` stage (design §8): probe the stored clip, cut its sampled
    frames and make its browser copy, then record them. A photo has nothing to
    prepare. A cancel or a deletion that arrives meanwhile wins: nothing is recorded."""

    def handle(conn: sqlite3.Connection, photo_id: int) -> None:
        row = conn.execute(
            "SELECT storage_key, content_hash, media_type FROM photos WHERE id = ?", (photo_id,)
        ).fetchone()
        if row is None or row["media_type"] != "video":
            return
        source = originals.local_path(row["storage_key"])
        if source is None or not source.is_file():
            raise FileNotFoundError(row["storage_key"])
        metadata = probe_video(source)
        check_length(source, metadata)
        try:
            prepared = prepare_video(
                PrepareParams(
                    source=source, content_hash=row["content_hash"], metadata=metadata,
                    frame_edge=frame_edge,
                    on_progress=lambda part: record_progress(conn, photo_id, "video_prepare", part),
                    should_stop=lambda: cancel_requested(conn, photo_id, "video_prepare"),
                ),
                derived,
            )
        except PreparationCancelled as cancelled:
            raise StageCancelled() from cancelled
        except (TimeoutError, subprocess.TimeoutExpired) as expired:
            # An ffmpeg run that reached its deadline would reach it again: one account's
            # clip must not hold the shared worker for several deadlines (§8).
            raise StageFailedForGood(str(expired)) from expired
        _record(conn, derived, photo_id, row["content_hash"], metadata, prepared)

    return handle


def _record(
    conn: sqlite3.Connection,
    derived: Storage,
    photo_id: int,
    content_hash: str,
    metadata: VideoMetadata,
    prepared: PreparedVideo,
) -> None:
    width, height = metadata.upright_size
    conn.execute("BEGIN IMMEDIATE")
    try:
        live = conn.execute("SELECT 1 FROM photos WHERE id = ?", (photo_id,)).fetchone()
        cancelled = live is not None and cancel_requested(conn, photo_id, "video_prepare")
        if live is not None and not cancelled:
            _replace_frames(conn, photo_id, prepared)
            conn.execute(
                "UPDATE photos SET playback_key = ?, duration_seconds = ?, width = ?,"
                " height = ? WHERE id = ?",
                (prepared.playback_key, metadata.seconds, width, height, photo_id),
            )
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    if live is None:
        _discard_unowned(conn, derived, content_hash)
    if live is None or cancelled:
        raise StageCancelled()


def _replace_frames(conn: sqlite3.Connection, photo_id: int, prepared: PreparedVideo) -> None:
    had_frames = conn.execute(
        "SELECT 1 FROM video_frames WHERE photo_id = ? LIMIT 1", (photo_id,)
    ).fetchone() is not None
    clear_frame_vectors(conn, photo_id)
    conn.execute("DELETE FROM video_frames WHERE photo_id = ?", (photo_id,))
    conn.executemany(
        "INSERT INTO video_frames(photo_id, sample_index, at_seconds, storage_key)"
        " VALUES (?, ?, ?, ?)",
        [(photo_id, f.index, f.at_seconds, f.storage_key) for f in prepared.frames],
    )
    if had_frames:
        # New frames make every frame vector and caption stale: index them again.
        for stage in ("thumbnail", "embed", "taxonomy", "caption"):
            reprocess_one(conn, photo_id, stage)
