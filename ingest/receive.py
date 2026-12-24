import hashlib
import io
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

from ingest.exif import ExifFacts, read_exif
from ingest.facets import derive_facets, store_facets
from ingest.jobs import VIDEO_STAGES, enqueue
from ingest.video import check_decodable, probe_video
from storage.base import Storage
from storage.keys import content_key, suffix_of

HASH_CHUNK_BYTES = 1024 * 1024


class HashMismatchError(ValueError):
    """The bytes received do not hash to what the client declared."""


class UnreadableImageError(ValueError):
    """The bytes are not an image this build can open."""


@dataclass(frozen=True)
class ReceiveResult:
    photo_id: int
    content_hash: str
    created: bool
    source_added: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceiveFileParams:
    owner_id: int
    upload_id: int
    rel_path: str
    declared_hash: str
    source: Path
    mtime: float | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def known_hashes(conn: sqlite3.Connection, owner_id: int, hashes: Iterable[str]) -> set[str]:
    """Which of these hashes this owner already has. Drives the upload probe."""
    wanted = list(dict.fromkeys(hashes))
    found: set[str] = set()
    # SQLite's parameter limit is 999 by default, so ask in chunks.
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        placeholders = ", ".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT content_hash FROM photos WHERE owner_id = ?"
            f" AND content_hash IN ({placeholders})",
            (owner_id, *chunk),
        )
        found.update(row["content_hash"] for row in rows)
    return found


def _add_source(
    conn: sqlite3.Connection,
    photo_id: int,
    upload_id: int,
    rel_path: str,
    mtime: float | None,
) -> bool:
    cursor = conn.execute(
        "INSERT INTO photo_sources(photo_id, upload_id, rel_path, filename, mtime)"
        " VALUES (?, ?, ?, ?, ?) ON CONFLICT(photo_id, rel_path) DO NOTHING",
        (photo_id, upload_id, rel_path, PurePosixPath(rel_path).name, mtime),
    )
    return cursor.rowcount == 1


def link_existing(
    conn: sqlite3.Connection,
    *,
    owner_id: int,
    upload_id: int,
    rel_path: str,
    content_hash: str,
    mtime: float | None = None,
) -> int | None:
    """Record another local path for content already held. Returns None if unknown.

    This is what keeps duplicate detection honest when the probe tells the client
    not to send bytes it already has — the path still has to be recorded.
    """
    row = conn.execute(
        "SELECT id FROM photos WHERE owner_id = ? AND content_hash = ?",
        (owner_id, content_hash),
    ).fetchone()
    if row is None:
        return None
    _add_source(conn, int(row["id"]), upload_id, rel_path, mtime)
    return int(row["id"])


def receive(
    conn: sqlite3.Connection,
    originals: Storage,
    *,
    owner_id: int,
    upload_id: int,
    rel_path: str,
    declared_hash: str,
    data: bytes,
    mtime: float | None = None,
) -> ReceiveResult:
    """Turn uploaded bytes into a photo, or another source for one already held."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != declared_hash.lower():
        raise HashMismatchError(f"declared {declared_hash!r}, received {digest!r}")

    existing = conn.execute(
        "SELECT id FROM photos WHERE owner_id = ? AND content_hash = ?", (owner_id, digest)
    ).fetchone()
    if existing is not None:
        photo_id = int(existing["id"])
        return ReceiveResult(
            photo_id=photo_id,
            content_hash=digest,
            created=False,
            source_added=_add_source(conn, photo_id, upload_id, rel_path, mtime),
        )

    # Open before storing, so a non-image never leaves a file or a row behind.
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise UnreadableImageError(f"{rel_path}: {error}") from error

    key = content_key(digest, suffix_of(rel_path))
    originals.write(key, data)

    local = originals.local_path(key)
    facts = read_exif(local) if local is not None else None
    now = _now()
    # One write lock for the photo, its facets, source and jobs. As separate autocommits
    # each upload thread queued for the lock ~10 times, and under a burst of uploads one
    # of those waits outlasted the busy timeout ("database is locked").
    conn.execute("BEGIN IMMEDIATE")
    try:
        cursor = conn.execute(
            "INSERT INTO photos(owner_id, content_hash, storage_key, bytes, width, height,"
            " shot_at, camera, lens, gps_lat, gps_lon, exif_json, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                owner_id, digest, key, len(data),
                facts.width if facts else None,
                facts.height if facts else None,
                facts.shot_at if facts else None,
                facts.camera if facts else None,
                facts.lens if facts else None,
                facts.gps_lat if facts else None,
                facts.gps_lon if facts else None,
                json.dumps(facts.raw) if facts else None,
                now, now,
            ),
        )
        photo_id = int(cursor.lastrowid)
        if facts is not None:
            store_facets(
                conn, photo_id, derive_facets(facts, width=facts.width, height=facts.height)
            )
        added = _add_source(conn, photo_id, upload_id, rel_path, mtime)
        enqueue(conn, photo_id, "thumbnail")
        enqueue(conn, photo_id, "embed")
        enqueue(conn, photo_id, "taxonomy")
        enqueue(conn, photo_id, "caption")
        enqueue(conn, photo_id, "caption_embed")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return ReceiveResult(
        photo_id=photo_id, content_hash=digest, created=True, source_added=added
    )


def _file_digest(source: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as data:
        while chunk := data.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _stored_key(conn: sqlite3.Connection, content_hash: str, rel_path: str) -> str:
    """The key these bytes already live under in any account, else a new one."""
    row = conn.execute(
        "SELECT storage_key FROM photos WHERE content_hash = ? ORDER BY id LIMIT 1",
        (content_hash,),
    ).fetchone()
    return row["storage_key"] if row is not None else content_key(content_hash, suffix_of(rel_path))


def receive_file(
    conn: sqlite3.Connection, originals: Storage, params: ReceiveFileParams
) -> ReceiveResult:
    """Turn an uploaded clip on disk into a library item, or another source for one
    already held (design §3.2b).

    The file is hashed and copied in bounded chunks, so a clip of any size never sits
    in memory. It is checked for a decodable video stream before anything is stored.
    The write lock is taken only for the short row insert, never while hashing,
    probing or copying; a receipt of the same bytes that won the race meanwhile is
    found again under the lock and becomes another source of that item.
    """
    digest = _file_digest(params.source)
    if digest != params.declared_hash.lower():
        raise HashMismatchError(f"declared {params.declared_hash!r}, received {digest!r}")

    held = conn.execute(
        "SELECT id FROM photos WHERE owner_id = ? AND content_hash = ?",
        (params.owner_id, digest),
    ).fetchone()
    if held is not None:
        photo_id = int(held["id"])
        added = _add_source(conn, photo_id, params.upload_id, params.rel_path, params.mtime)
        return ReceiveResult(
            photo_id=photo_id, content_hash=digest, created=False, source_added=added
        )

    facts = probe_video(params.source)
    check_decodable(params.source, facts)
    key = _stored_key(conn, digest, params.rel_path)
    if not originals.exists(key):
        originals.write_file(key, params.source)

    width, height = facts.upright_size
    now = _now()
    conn.execute("BEGIN IMMEDIATE")
    try:
        existing = conn.execute(
            "SELECT id FROM photos WHERE owner_id = ? AND content_hash = ?",
            (params.owner_id, digest),
        ).fetchone()
        if existing is not None:
            photo_id = int(existing["id"])
            added = _add_source(conn, photo_id, params.upload_id, params.rel_path, params.mtime)
            conn.execute("COMMIT")
            return ReceiveResult(
                photo_id=photo_id, content_hash=digest, created=False, source_added=added
            )
        cursor = conn.execute(
            "INSERT INTO photos(owner_id, content_hash, storage_key, media_type,"
            " duration_seconds, bytes, width, height, shot_at, camera, exif_json,"
            " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                params.owner_id, digest, key, "video", facts.seconds,
                params.source.stat().st_size, width, height, facts.shot_at, facts.camera,
                json.dumps(facts.raw), now, now,
            ),
        )
        photo_id = int(cursor.lastrowid)
        store_facets(conn, photo_id, derive_facets(
            ExifFacts(shot_at=facts.shot_at, camera=facts.camera, width=width, height=height),
            width=width, height=height,
        ))
        added = _add_source(conn, photo_id, params.upload_id, params.rel_path, params.mtime)
        for stage in VIDEO_STAGES:
            enqueue(conn, photo_id, stage)
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return ReceiveResult(photo_id=photo_id, content_hash=digest, created=True, source_added=added)

