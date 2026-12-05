"""Shared data builders of the near-duplicate QA tests (TECH-73)."""

import io
import math
import re
import sqlite3

import numpy as np
from PIL import Image

from config import Settings
from embedding.base import EMBED_DIM
from embedding.store import write_vector
from ingest.thumbs import thumb_key
from storage.keys import content_key
from tests.factories import add_photo

OWNER = 1
OTHER_OWNER = 2
GRID_PX = 320
DETAIL_PX = 1600
HEX16 = re.compile(r"[0-9a-f]{16}")


def require_duplicate_schema(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
    assert "duplicate_of" in columns, "photos has no duplicate_of column"
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'photo_removals'"
    ).fetchone()
    assert table is not None, "the schema has no photo_removals outbox"


def duplicate_of(conn: sqlite3.Connection, photo_id: int) -> int | None:
    require_duplicate_schema(conn)
    row = conn.execute("SELECT duplicate_of FROM photos WHERE id = ?", (photo_id,)).fetchone()
    assert row is not None, f"photo {photo_id} is gone"
    return row["duplicate_of"]


def link(conn: sqlite3.Connection, member_id: int, main_id: int) -> None:
    require_duplicate_schema(conn)
    conn.execute("UPDATE photos SET duplicate_of = ? WHERE id = ?", (main_id, member_id))


def removal_requested(conn: sqlite3.Connection, photo_id: int) -> bool:
    require_duplicate_schema(conn)
    return conn.execute(
        "SELECT 1 FROM photo_removals WHERE photo_id = ?", (photo_id,)
    ).fetchone() is not None


def library_photo(
    conn: sqlite3.Connection,
    tag: str,
    *,
    owner_id: int = OWNER,
    pixels: tuple[int, int] = (4000, 3000),
    size_bytes: int = 1_000_000,
    phash: str | None = None,
    **columns: object,
) -> int:
    """A photo that is in the library grid (it has a thumbnail key)."""
    content_hash = f"{tag:0>64}"[-64:]
    return add_photo(
        conn, owner_id=owner_id, content_hash=content_hash,
        thumb_key=thumb_key(content_hash, GRID_PX),
        width=pixels[0], height=pixels[1], bytes=size_bytes, phash=phash, **columns,
    )


def content_hash_of(conn: sqlite3.Connection, photo_id: int) -> str:
    return conn.execute(
        "SELECT content_hash FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["content_hash"]


def scene(seed: int, width: int = 480, height: int = 360) -> np.ndarray:
    """A smooth, asymmetric picture of coloured blobs: its mirror has the same colours
    and a different layout."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(float)
    image = (x / width)[..., None] * np.array([60.0, 30.0, 10.0])
    for _ in range(6):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        radius = rng.uniform(30, 120)
        colour = rng.uniform(0, 255, 3)
        blob = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius * radius)))
        image = image + blob[..., None] * colour
    return np.clip(image, 0, 255).astype(np.uint8)


def burst_frame(picture: np.ndarray) -> np.ndarray:
    """The next frame of a burst: moved 3 px and a little brighter."""
    return np.clip(np.roll(picture, 3, axis=1).astype(int) + 8, 0, 255).astype(np.uint8)


def jpeg(picture: np.ndarray, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def store_thumbnails(app_context, photo_id: int, data: bytes) -> None:
    content_hash = content_hash_of(app_context.conn, photo_id)
    for px in (GRID_PX, DETAIL_PX):
        app_context.derived.write(thumb_key(content_hash, px), data)


def store_original(app_context, photo_id: int, data: bytes) -> str:
    key = content_key(content_hash_of(app_context.conn, photo_id), ".jpg")
    app_context.originals.write(key, data)
    return key


def unit_vector(index: int) -> list[float]:
    vector = [0.0] * EMBED_DIM
    vector[index] = 1.0
    return vector


def embed_pair(conn: sqlite3.Connection, first: int, second: int, cosine: float) -> None:
    """Give two photos image vectors whose cosine is exactly `cosine`."""
    other = math.sqrt(1.0 - cosine * cosine)
    write_vector(conn, first, unit_vector(0))
    tilted = [0.0] * EMBED_DIM
    tilted[0], tilted[1] = cosine, other
    write_vector(conn, second, tilted)
    conn.execute(
        "UPDATE photos SET embedding_model = 'fake' WHERE id IN (?, ?)", (first, second)
    )


def models_down(monkeypatch) -> None:
    """Every model client fails to build, so only model-free work can run."""
    def unavailable(self, *args, **kwargs):
        raise RuntimeError("the models service is unavailable in this test")

    for name in ("build_embedder", "build_models_client", "build_inference_client"):
        monkeypatch.setattr(Settings, name, unavailable)


def bits(count: int, *, high: bool = False) -> str:
    """A 16-hex pHash with `count` set bits, from the low end (or the high end)."""
    value = (1 << count) - 1
    if high:
        value <<= 64 - count
    return f"{value:016x}"
