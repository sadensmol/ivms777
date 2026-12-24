"""Near-duplicate photos (design §6.1): a perceptual hash per photo and one main photo
per group of photos that look the same.

Both steps run in drain group 1 and load no model (§5.1). The hash is a 64-bit DCT
perceptual hash of the upright detail thumbnail. A member of a group points to its main
photo in `photos.duplicate_of`; a main photo and a photo in no group hold NULL.
"""

import hashlib
import io
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from PIL import Image, UnidentifiedImageError

from db.settings import get_setting, set_setting
from embedding.store import read_vector
from ingest.thumbs import thumb_key
from storage.base import Storage

logger = logging.getLogger(__name__)

HASH_BITS = 64
_HASH_EDGE = 8
_SAMPLE_EDGE = 32
_SIGNATURE_KEY = "duplicates_signature"
# Photos per numpy block of the grouping: a 256 x 10 000 hash matrix is ~20 MB.
_BLOCK = 256


@dataclass(frozen=True, slots=True, kw_only=True)
class DuplicateRule:
    """Two photos are near-duplicates when their hashes differ in at most `phash_max`
    bits and, when both have an image vector, the vectors' cosine is at least
    `image_min`."""

    phash_max: int
    image_min: float


@cache
def _dct_matrix(size: int) -> np.ndarray:
    index = np.arange(size)
    return np.cos(np.pi * (2 * index[None, :] + 1) * index[:, None] / (2 * size))


def perceptual_hash(image: Image.Image) -> str:
    """The 16-hex-character DCT perceptual hash of `image`."""
    gray = image.convert("L").resize((_SAMPLE_EDGE, _SAMPLE_EDGE), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct = _dct_matrix(_SAMPLE_EDGE)
    low = (dct @ pixels @ dct.T)[:_HASH_EDGE, :_HASH_EDGE].flatten()
    value = 0
    for bit in low > np.median(low):
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hash_distance(first: str, second: str) -> int:
    """The number of bits in which two hashes differ."""
    return (int(first, 16) ^ int(second, 16)).bit_count()


def likeness_percent(first: str, second: str) -> float:
    """How alike two hashes are, 0-100: the share of equal bits."""
    return 100.0 * (1 - hash_distance(first, second) / HASH_BITS)


def backfill_phashes(conn: sqlite3.Connection, derived: Storage, detail_px: int) -> int:
    """Hash every photo that has a thumbnail and no hash yet. Returns the count hashed.

    A thumbnail that cannot be read is skipped with a warning and tried again on the
    next pass; it never fails the pass."""
    rows = conn.execute(
        "SELECT id, content_hash FROM photos"
        " WHERE thumb_key IS NOT NULL AND phash IS NULL AND media_type = 'image'"
    ).fetchall()
    hashed = 0
    for row in rows:
        try:
            data = derived.read(thumb_key(row["content_hash"], detail_px))
            with Image.open(io.BytesIO(data)) as image:
                value = perceptual_hash(image)
        except (OSError, UnidentifiedImageError) as error:
            logger.warning("cannot hash photo %s: %s", row["id"], error)
            continue
        conn.execute("UPDATE photos SET phash = ? WHERE id = ?", (value, row["id"]))
        hashed += 1
    return hashed


def regroup_duplicates(conn: sqlite3.Connection, owner_id: int, rule: DuplicateRule) -> bool:
    """Compute the owner's near-duplicate groups again. Returns False when the photos,
    their hashes and their image vectors did not change since the last run."""
    rows = conn.execute(
        "SELECT id, phash, COALESCE(width, 0) * COALESCE(height, 0) AS pixels,"
        " COALESCE(bytes, 0) AS size FROM photos"
        " WHERE owner_id = ? AND phash IS NOT NULL ORDER BY id",
        (owner_id,),
    ).fetchall()
    ids = [int(row["id"]) for row in rows]
    embedded = _embedded_ids(conn, ids)
    signature = _signature(rows, embedded, rule)
    if get_setting(conn, owner_id, _SIGNATURE_KEY) == signature:
        return False

    ordered = sorted(rows, key=lambda row: (-row["pixels"], -row["size"], row["id"]))
    vectors = _UnitVectors(conn, embedded)
    main_of = _assign_mains(
        np.array([int(row["phash"], 16) for row in ordered], dtype=np.uint64),
        [int(row["id"]) for row in ordered],
        lambda photo_id, main_id: _alike(
            vectors.get(photo_id), vectors.get(main_id), rule.image_min),
        rule.phash_max,
    )

    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "UPDATE photos SET duplicate_of = NULL WHERE owner_id = ? AND duplicate_of IS NOT NULL",
            (owner_id,),
        )
        conn.executemany(
            "UPDATE photos SET duplicate_of = ? WHERE id = ?",
            [(main, photo_id) for photo_id, main in main_of.items()],
        )
        set_setting(conn, owner_id, _SIGNATURE_KEY, signature)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return True


def _embedded_ids(conn: sqlite3.Connection, ids: list[int]) -> set[int]:
    if not ids:
        return set()
    owned = set(ids)
    return {int(row["rowid"]) for row in conn.execute("SELECT rowid FROM photo_vec")
            if int(row["rowid"]) in owned}


def _assign_mains(
    hashes: np.ndarray,
    ids: list[int],
    alike: Callable[[int, int], bool],
    phash_max: int,
) -> dict[int, int]:
    """The greedy grouping: walk the photos in main-photo order; each joins the first
    main photo that is hash-close and `alike`, else becomes a main photo. Returns
    member id -> main id.

    It works in blocks so numpy does the hash comparisons: one matrix of the block
    against the main photos before it, one of the block against itself. A photo close
    to none of them is a main photo at once; only the few close ones are checked one
    by one, so the Python work is small even when every photo is a main photo."""
    main_hashes = np.empty(len(ids), dtype=np.uint64)
    main_ids: list[int] = []
    main_of: dict[int, int] = {}
    for start in range(0, len(ids), _BLOCK):
        block = hashes[start:start + _BLOCK]
        before = len(main_ids)
        prior = np.bitwise_count(block[:, None] ^ main_hashes[None, :before]) <= phash_max
        inner = np.bitwise_count(block[:, None] ^ block[None, :]) <= phash_max
        needs_check = prior.any(axis=1) | np.tril(inner, k=-1).any(axis=1)
        block_mains: list[int] = []
        for offset, photo_id in enumerate(ids[start:start + _BLOCK]):
            main_id = None
            if needs_check[offset]:
                candidates = [main_ids[index] for index in np.flatnonzero(prior[offset])]
                candidates += [ids[start + other] for other in block_mains if inner[offset, other]]
                main_id = next((main for main in candidates if alike(photo_id, main)), None)
            if main_id is None:
                main_ids.append(photo_id)
                block_mains.append(offset)
                main_hashes[len(main_ids) - 1] = block[offset]
            else:
                main_of[photo_id] = main_id
    return main_of


class _UnitVectors:
    """The image vectors of embedded photos, read one at a time and only when asked:
    the grouping needs them only for hash-close pairs."""

    def __init__(self, conn: sqlite3.Connection, embedded: set[int]) -> None:
        self._conn = conn
        self._embedded = embedded
        self._cache: dict[int, np.ndarray | None] = {}

    def get(self, photo_id: int) -> np.ndarray | None:
        if photo_id not in self._embedded:
            return None
        if photo_id not in self._cache:
            raw = read_vector(self._conn, photo_id)
            vector = np.asarray(raw, dtype=np.float64) if raw is not None else None
            norm = float(np.linalg.norm(vector)) if vector is not None else 0.0
            self._cache[photo_id] = vector / norm if vector is not None and norm > 0 else None
        return self._cache[photo_id]


def _alike(first: np.ndarray | None, second: np.ndarray | None, image_min: float) -> bool:
    """The image check of a hash-close pair: it applies only when both are embedded."""
    if first is None or second is None:
        return True
    return float(first @ second) >= image_min


def _signature(rows: list[sqlite3.Row], embedded: set[int], rule: DuplicateRule) -> str:
    digest = hashlib.sha256(f"{rule.phash_max}:{rule.image_min}".encode())
    for row in rows:
        flag = "e" if row["id"] in embedded else "-"
        digest.update(f"|{row['id']}:{row['phash']}:{row['pixels']}:{row['size']}:{flag}".encode())
    return digest.hexdigest()


def duplicate_group(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> list[int]:
    """The ids of the near-duplicate group that holds `photo_id`, main photo first, then
    the members by id. Empty when the photo is in no group."""
    row = conn.execute(
        "SELECT COALESCE(duplicate_of, id) AS main FROM photos WHERE id = ? AND owner_id = ?",
        (photo_id, owner_id),
    ).fetchone()
    if row is None:
        return []
    members = [int(member["id"]) for member in conn.execute(
        "SELECT id FROM photos WHERE duplicate_of = ? AND owner_id = ? ORDER BY id",
        (row["main"], owner_id),
    )]
    return [int(row["main"]), *members] if members else []
