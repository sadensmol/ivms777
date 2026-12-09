"""A large library groups exactly like the plain greedy rule (TECH-73, AC2, AC3).

The grouping pass compares hashes in blocks; groups that cross a block boundary must
come out the same as a photo-by-photo walk."""

import numpy as np

from embedding.base import EMBED_DIM
from embedding.store import write_vector
from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab
from tests.duplicates_qa.support import duplicate_of, library_photo, models_down
from web.app import VOCAB_PATH

PHOTOS = 700
SCENES = 45
PHASH_MAX = 10
IMAGE_MIN = 0.90
BLOCK = 256
SIZES = ((4000, 3000), (3000, 2000), (2000, 1500))
BYTES = (1_000, 2_000)
SEED = 73


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _expected_mains(photos: list[dict]) -> dict[int, int | None]:
    """The rule of AC2 and AC3, walked one photo at a time."""
    ordered = sorted(photos, key=lambda p: (-p["pixels"], -p["bytes"], p["id"]))
    mains: list[dict] = []
    result: dict[int, int | None] = {}
    for photo in ordered:
        found = None
        for main in mains:
            if (photo["hash"] ^ main["hash"]).bit_count() > PHASH_MAX:
                continue
            first, second = photo["vector"], main["vector"]
            if first is not None and second is not None and float(first @ second) < IMAGE_MIN:
                continue
            found = main["id"]
            break
        result[photo["id"]] = found
        if found is None:
            mains.append(photo)
    return result


def test_a_large_library_groups_like_the_photo_by_photo_rule(ctx, monkeypatch):
    models_down(monkeypatch)
    rng = np.random.default_rng(SEED)
    scene_hashes = [int(rng.integers(0, 2**63)) * 2 + int(rng.integers(0, 2)) for _ in range(SCENES)]
    scene_vectors = [_unit(rng.normal(size=EMBED_DIM)) for _ in range(SCENES)]
    photos: list[dict] = []
    for index in range(PHOTOS):
        scene = int(rng.integers(0, SCENES))
        value = scene_hashes[scene]
        for bit in rng.choice(64, size=int(rng.integers(0, 13)), replace=False):
            value ^= 1 << int(bit)
        width, height = SIZES[int(rng.integers(0, len(SIZES)))]
        size_bytes = BYTES[int(rng.integers(0, len(BYTES)))]
        photo_id = library_photo(
            ctx.conn, f"q{index}", phash=f"{value:016x}",
            pixels=(width, height), size_bytes=size_bytes,
        )
        vector = None
        if rng.random() < 0.5:
            raw = _unit(scene_vectors[scene] + rng.normal(scale=0.0098, size=EMBED_DIM))
            write_vector(ctx.conn, photo_id, raw.tolist())
            ctx.conn.execute("UPDATE photos SET embedding_model = 'fake' WHERE id = ?", (photo_id,))
            vector = _unit(np.asarray(raw, dtype=np.float32).astype(np.float64))
        photos.append({"id": photo_id, "hash": value, "pixels": width * height,
                       "bytes": size_bytes, "vector": vector})
    expected = _expected_mains(photos)
    position = {photo_id: rank for rank, photo_id in enumerate(
        p["id"] for p in sorted(photos, key=lambda p: (-p["pixels"], -p["bytes"], p["id"])))}
    crossing = [member for member, main in expected.items()
                if main is not None and position[member] // BLOCK != position[main] // BLOCK]
    refused_by_cosine = sum(
        1 for p in photos for q in photos
        if p["id"] < q["id"] and (p["hash"] ^ q["hash"]).bit_count() <= PHASH_MAX
        and p["vector"] is not None and q["vector"] is not None
        and float(p["vector"] @ q["vector"]) < IMAGE_MIN
    )
    assert crossing, "the data must hold groups that cross a block boundary"
    assert refused_by_cosine, "the data must hold hash-close pairs that the cosine refuses"

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    actual = {photo["id"]: duplicate_of(ctx.conn, photo["id"]) for photo in photos}
    assert actual == expected
