import hashlib
import io
import subprocess
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageStat

from embedding.fakes import FakeEmbedder


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jpeg_bytes(size: tuple[int, int] = (64, 48), color: str = "red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def jpeg_bytes_with_exif(
    when: str = "2025:07:12 14:30:00", model: str = "TestCam"
) -> bytes:
    image = Image.new("RGB", (64, 48), "blue")
    exif = image.getexif()
    exif[0x0110] = model          # Model
    exif[0x9003] = when           # DateTimeOriginal
    exif[0x010F] = "TestMake"     # Make
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def make_jpeg(path: Path, size: tuple[int, int] = (64, 48), color: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")
    return path


def make_jpeg_with_exif(
    path: Path, when: str = "2025:07:12 14:30:00", model: str = "TestCam"
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (64, 48), "blue")
    exif = image.getexif()
    exif[0x0110] = model          # Model
    exif[0x9003] = when           # DateTimeOriginal
    exif[0x010F] = "TestMake"     # Make
    image.save(path, format="JPEG", exif=exif)
    return path


CLIP_SIZE = (64, 36)
CLIP_FPS = 4
CLIP_SHOT_AT = "2025-07-12T10:00:00"
CLIP_CAMERA = "TestCam"


def _ffmpeg(*arguments: str) -> None:
    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *arguments],
        check=True, capture_output=True, timeout=60,
    )


def _muxer(path: Path) -> str:
    return "mov" if path.suffix.lower() == ".mov" else "mp4"


def make_clip(
    path: Path,
    colors: Sequence[str] = ("red",),
    seconds_each: float = 7.0,
    *,
    rotation: int = 0,
    tagged: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = CLIP_SIZE
    inputs: list[str] = []
    for color in colors:
        inputs += ["-f", "lavfi", "-i",
                   f"color=c={color}:s={width}x{height}:r={CLIP_FPS}:d={seconds_each}"]
    scenes = "".join(f"[{n}:v]" for n in range(len(colors)))
    tags: list[str] = []
    if tagged:
        tags = ["-metadata", f"com.apple.quicktime.creationdate={CLIP_SHOT_AT}+0000",
                "-metadata", f"com.apple.quicktime.model={CLIP_CAMERA}",
                "-movflags", "use_metadata_tags"]
    plain = path.with_name(f"plain-{path.stem}.mp4") if rotation else path
    _ffmpeg(*inputs, "-filter_complex", f"{scenes}concat=n={len(colors)}:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "mpeg4", "-q:v", "5", "-pix_fmt", "yuv420p",
            *tags, "-f", _muxer(plain), str(plain))
    if rotation:
        _ffmpeg("-display_rotation", str(rotation), "-i", str(plain), "-c", "copy",
                *tags, "-f", _muxer(path), str(path))
        plain.unlink()
    return path


def make_audio_only_clip(path: Path, seconds: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:a", "aac", "-f", _muxer(path), str(path))
    return path


def dominant_color(image: Image.Image) -> str:
    means = ImageStat.Stat(image.convert("RGB")).mean
    return ("red", "green", "blue")[means.index(max(means))]


class ColorEmbedder(FakeEmbedder):
    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        return self.embed_texts([dominant_color(image) for image in images])


class ColorCaptionBackend:
    def __init__(self, words: dict[str, str]) -> None:
        self.words = words

    def caption(self, image: bytes) -> dict:
        with Image.open(io.BytesIO(image)) as opened:
            word = self.words[dominant_color(opened)]
        return {"caption": f"a {word}", "title": word, "description": f"a {word}",
                "model": "fake-vlm"}


def process_library(ctx) -> None:
    from ingest.pipeline import drain_pass
    from ingest.vocab import load_vocab
    from web.app import VOCAB_PATH

    drain_pass(ctx, load_vocab(VOCAB_PATH))
