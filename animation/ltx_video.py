"""The video model in a `TorchWorker` child (design §4.1, §5.1 `/video/clip`, §8.1
`video`, §11.2).

Models-service-only. It turns ONE upright image and a text prompt into a clip of a few
seconds: LTX-Video 2B 0.9.6 distilled through `diffusers`, pinned in
`models/catalog.py:VIDEO_MODELS`. The transformer and the VAE come from the distilled
single file; the T5 text encoder, the tokenizer and the scheduler from the same repo
commit.

Module scope imports no torch and no diffusers: importing this module must not build a
torch context in the importing process (CLAUDE.md § "One model process").

Licence: LTXV Open Weights License 0.X.
"""

import io
import math
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from models.catalog import VIDEO_MODELS, ModelEntry

FPS = 24
# LTX takes 8k + 1 frames, and widths and heights that are multiples of 32.
FRAME_STEP = 8
MAX_FRAMES = 121
LANDSCAPE = (768, 512)
PORTRAIT = (512, 768)
SQUARE = (704, 704)
# The distilled model's own schedule: 8 steps, no guidance (the model card's settings).
TIMESTEPS = [1000, 993, 987, 981, 975, 909, 725, 0.03]
DECODE_TIMESTEP = 0.05
DECODE_NOISE_SCALE = 0.025
NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
SINGLE_FILE = "ltxv-2b-0.9.6-distilled-04-25.safetensors"
# The start of the load error for absent weights; `/video/clip` answers 503 on it.
WEIGHTS_MISSING = "video weights are not on disk"


def _entry(revision: str) -> ModelEntry:
    for entry in VIDEO_MODELS:
        if entry.source.revision == revision:
            return entry
    raise RuntimeError(f"no video model of revision {revision!r} is declared in the catalog")


def frame_size(width: int, height: int) -> tuple[int, int]:
    """The model's frame for a picture of this shape."""
    ratio = width / height
    if ratio >= 1.15:
        return LANDSCAPE
    if ratio <= 0.87:
        return PORTRAIT
    return SQUARE


def frame_count(seconds: float) -> int:
    """The 8k + 1 frames that cover `seconds` at 24 fps, at most `MAX_FRAMES`."""
    steps = max(1, math.ceil(seconds * FPS / FRAME_STEP))
    return min(steps * FRAME_STEP + 1, MAX_FRAMES)


def encode_mp4(frames: list[Image.Image], fps: int = FPS) -> bytes:
    """H.264 MP4 of RGB frames, with the `imageio-ffmpeg` binary."""
    import imageio_ffmpeg

    width, height = frames[0].size
    raw = b"".join(frame.convert("RGB").tobytes() for frame in frames)
    # A file, not a pipe: the MP4 muxer seeks back to write its index.
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "clip.mp4"
        done = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "rawvideo", "-pix_fmt",
             "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
             "-crf", "14", "-pix_fmt", "yuv420p", str(out)],
            input=raw, capture_output=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(
                f"cannot encode the clip: {done.stderr.decode(errors='replace')[-400:]}")
        return out.read_bytes()


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class LTXVideo:
    def __init__(self, repo: str, device: str, revision: str) -> None:
        # GPU only (`docs/design.md` §3.1): there is no CPU fallback and no CPU offload.
        if device != "mps" and not str(device).startswith("cuda"):
            raise RuntimeError(f"the video model runs on mps or cuda only, not {device!r}")

        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        entry = _entry(revision)
        # The PINNED snapshot on disk only: a child never downloads.
        try:
            path = Path(snapshot_download(repo, revision=revision, local_files_only=True,
                                          allow_patterns=list(entry.files)))
        except LocalEntryNotFoundError as exc:
            raise RuntimeError(f"{WEIGHTS_MISSING}: revision {revision}, run `make models`") from exc
        if path.name != revision:
            raise RuntimeError(f"video snapshot {path.name!r} is not the pinned revision {revision!r}")

        import torch
        from diffusers import (
            AutoencoderKLLTXVideo,
            LTXImageToVideoPipeline,
            LTXVideoTransformer3DModel,
        )

        dtype = torch.bfloat16
        single = str(path / SINGLE_FILE)
        transformer = LTXVideoTransformer3DModel.from_single_file(single, torch_dtype=dtype)
        vae = AutoencoderKLLTXVideo.from_single_file(single, torch_dtype=dtype)
        pipe = LTXImageToVideoPipeline.from_pretrained(
            str(path), transformer=transformer, vae=vae, torch_dtype=dtype)
        pipe.vae.enable_tiling()
        self._pipe = pipe.to(device)
        self._torch = torch
        self._device = device
        self.revision = revision
        self._key = entry.key

    def clip(self, image: bytes, prompt: str, seconds: float, seed: int | None) -> dict:
        """One clip: `{video: MP4 bytes, last_frame: PNG bytes, seconds, fps, width,
        height, model, revision, elapsed_s}`, or `{refused, revision}` with the reason for
        an input it cannot take. A refusal is an answer, not an error: a child's exception
        reaches the parent only as text."""
        started = time.monotonic()
        if seconds <= 0:
            return {"refused": "a clip needs a positive length", "revision": self.revision}
        try:
            picture = ImageOps.exif_transpose(Image.open(io.BytesIO(image))).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            return {"refused": f"the image cannot be read: {exc}", "revision": self.revision}
        width, height = frame_size(*picture.size)
        picture = ImageOps.fit(picture, (width, height), Image.Resampling.LANCZOS)
        frames = frame_count(seconds)
        generator = self._torch.Generator(device="cpu").manual_seed(seed or 0)
        with self._torch.inference_mode():
            result = self._pipe(
                image=picture, prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
                width=width, height=height, num_frames=frames, frame_rate=FPS,
                timesteps=TIMESTEPS, guidance_scale=1.0, decode_timestep=DECODE_TIMESTEP,
                decode_noise_scale=DECODE_NOISE_SCALE, generator=generator,
                output_type="pil")
        made = list(result.frames[0])
        return {"video": encode_mp4(made), "last_frame": png(made[-1]),
                "seconds": (len(made) - 1) / FPS, "fps": FPS, "width": width,
                "height": height, "model": self._key, "revision": self.revision,
                "elapsed_s": time.monotonic() - started}
