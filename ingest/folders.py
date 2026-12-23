"""Upload folders as a first-class list, with outbox-driven deletion (§3.2c), and the
removal of one near-duplicate photo from the library (§6.1).

A "folder" is a distinct `uploads.root_label` for the owner. Deleting one removes
its library photos and ALL their metadata — never the source folder on disk. The
request only enqueues the intent (`folder_deletions`); a worker drains it, so the
cascade is reliable across restarts and never blocks the UI. Removing one photo of a
near-duplicate group runs the same way, through `photo_removals`, and deletes that
photo with the same cascade.
"""

import sqlite3
from datetime import UTC, datetime

from i18n import UserMessage
from ingest.duplicates import duplicate_group
from ingest.people import prune_empty_groups
from ingest.stacks import prune_small_stacks
from ingest.thumbs import thumb_key
from ingest.video import clear_frame_vectors, derived_video_keys
from storage.base import Storage


def _now() -> str:
    return datetime.now(UTC).isoformat()


def list_folders(conn: sqlite3.Connection, owner_id: int) -> list[dict]:
    """Every folder the owner has uploaded, with its live photo count and whether
    a deletion is in progress — the persistent list shown on `/upload`."""
    pending = {
        row["root_label"]
        for row in conn.execute(
            "SELECT root_label FROM folder_deletions WHERE owner_id = ?", (owner_id,)
        )
    }
    rows = conn.execute(
        "SELECT u.root_label AS folder, COUNT(DISTINCT ps.photo_id) AS photos"
        " FROM uploads u LEFT JOIN photo_sources ps ON ps.upload_id = u.id"
        " WHERE u.owner_id = ? GROUP BY u.root_label ORDER BY u.root_label",
        (owner_id,),
    ).fetchall()
    return [
        {"name": r["folder"], "photos": r["photos"], "deleting": r["folder"] in pending}
        for r in rows
    ]


def enqueue_folder_deletion(conn: sqlite3.Connection, owner_id: int, root_label: str) -> None:
    """Record intent to delete a folder from the library (§3.2c). Idempotent."""
    conn.execute(
        "INSERT INTO folder_deletions(owner_id, root_label, requested_at) VALUES (?, ?, ?)"
        " ON CONFLICT(owner_id, root_label) DO NOTHING",
        (owner_id, root_label, _now()),
    )


class PhotoRemovalRefused(UserMessage):
    """A removal the library does not allow; the message says why."""


def request_photo_removal(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    """Record the intent to remove one photo of a near-duplicate group from the library
    (§6.1). Idempotent. Refused when the photo is in no group, or when no photo of its
    group would stay."""
    _request_removals(conn, owner_id, photo_id, main_stays=False)


def request_group_removal(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> None:
    """Record the removal of every photo of the photo's near-duplicate group except its
    main photo, which stays in the library (§6.1). All or nothing: a refusal writes no
    row."""
    _request_removals(conn, owner_id, photo_id, main_stays=True)


def _request_removals(
    conn: sqlite3.Connection, owner_id: int, photo_id: int, *, main_stays: bool
) -> None:
    # The check and every insert share one write transaction, so a refused request
    # writes nothing and two requests can never both pass the last-photo check.
    conn.execute("BEGIN IMMEDIATE")
    try:
        group = duplicate_group(conn, owner_id, photo_id)
        if not group:
            raise PhotoRemovalRefused(
                "This photo has no near-duplicates, so it cannot be removed here.")
        removed = set(group[1:]) if main_stays else {photo_id}
        staying = set(group) - removal_requested_ids(conn, owner_id) - removed
        if not staying:
            raise PhotoRemovalRefused("At least one photo of the group must stay in the library.")
        now = _now()
        conn.executemany(
            "INSERT INTO photo_removals(owner_id, photo_id, requested_at) VALUES (?, ?, ?)"
            " ON CONFLICT(photo_id) DO NOTHING",
            [(owner_id, member, now) for member in sorted(removed)],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def removal_requested_ids(conn: sqlite3.Connection, owner_id: int) -> set[int]:
    """The owner's photos with a pending removal."""
    return {
        int(row["photo_id"]) for row in conn.execute(
            "SELECT photo_id FROM photo_removals WHERE owner_id = ?", (owner_id,)
        )
    }


def process_photo_removals(
    conn: sqlite3.Connection,
    originals: Storage,
    derived: Storage,
    owner_id: int,
    grid_px: int,
    detail_px: int,
) -> int:
    """Drain the photo-removal outbox: delete each photo and every trace of it, as a
    folder deletion does, then clear the outbox row. Returns the count."""
    pending = conn.execute(
        "SELECT id, photo_id FROM photo_removals WHERE owner_id = ?", (owner_id,)
    ).fetchall()
    for row in pending:
        _delete_photo(conn, originals, derived, row["photo_id"], grid_px, detail_px)
        conn.execute("DELETE FROM photo_removals WHERE id = ?", (row["id"],))
    if pending:
        _prune_empty_memories(conn, owner_id)
        prune_empty_groups(conn, owner_id)
        prune_small_stacks(conn, owner_id)
    return len(pending)


def process_folder_deletions(
    conn: sqlite3.Connection,
    originals: Storage,
    derived: Storage,
    owner_id: int,
    grid_px: int,
    detail_px: int,
) -> int:
    """Drain the deletion outbox: for each pending folder, remove its library
    photos (and every trace of them) then clear the outbox row. Returns count."""
    pending = conn.execute(
        "SELECT id, root_label FROM folder_deletions WHERE owner_id = ?", (owner_id,)
    ).fetchall()
    for row in pending:
        _delete_folder(conn, originals, derived, owner_id, row["root_label"], grid_px, detail_px)
        conn.execute("DELETE FROM folder_deletions WHERE id = ?", (row["id"],))
    return len(pending)


def _delete_folder(
    conn: sqlite3.Connection,
    originals: Storage,
    derived: Storage,
    owner_id: int,
    root_label: str,
    grid_px: int,
    detail_px: int,
) -> None:
    upload_ids = [
        r["id"] for r in conn.execute(
            "SELECT id FROM uploads WHERE owner_id = ? AND root_label = ?", (owner_id, root_label)
        )
    ]
    if not upload_ids:
        return
    placeholders = ", ".join("?" for _ in upload_ids)
    affected = [
        r["photo_id"] for r in conn.execute(
            f"SELECT DISTINCT photo_id FROM photo_sources WHERE upload_id IN ({placeholders})",
            upload_ids,
        )
    ]
    # A photo with no source outside this folder belonged only to it -> delete it
    # wholly. One still sourced from another folder is kept (only this path goes).
    # Photos go BEFORE the uploads: until the last file is removed the uploads still
    # name every affected photo, so a cleanup that fails halfway is found again on
    # the next pass from the outbox row it keeps.
    for photo_id in affected:
        if conn.execute(
            "SELECT 1 FROM photo_sources WHERE photo_id = ?"
            f" AND upload_id NOT IN ({placeholders}) LIMIT 1",
            (photo_id, *upload_ids),
        ).fetchone() is None:
            _delete_photo(conn, originals, derived, photo_id, grid_px, detail_px)
    # Drop the folder's uploads — cascades away its remaining photo_sources rows.
    conn.execute(f"DELETE FROM uploads WHERE id IN ({placeholders})", upload_ids)
    _prune_empty_memories(conn, owner_id)
    prune_empty_groups(conn, owner_id)
    prune_small_stacks(conn, owner_id)


def _prune_empty_memories(conn: sqlite3.Connection, owner_id: int) -> None:
    """Drop memory groups the delete cascade left with no photos (§3.2c, §11).

    A memory built from photos that all lived in the deleted folder keeps its
    `groups` row after its `group_photos` cascade away — an orphan that has no
    cover and crashes the Organize/chat memory card. Remove it and its
    `memory_fts` row so a dropped memory disappears from search in lockstep."""
    conn.execute(
        "DELETE FROM memory_fts WHERE rowid IN ("
        "  SELECT g.id FROM groups g WHERE g.owner_id = ? AND g.kind = 'memory'"
        "    AND NOT EXISTS (SELECT 1 FROM group_photos gp WHERE gp.group_id = g.id))",
        (owner_id,),
    )
    conn.execute(
        "DELETE FROM groups WHERE owner_id = ? AND kind = 'memory'"
        "  AND NOT EXISTS (SELECT 1 FROM group_photos gp WHERE gp.group_id = groups.id)",
        (owner_id,),
    )


def _delete_photo(
    conn: sqlite3.Connection,
    originals: Storage,
    derived: Storage,
    photo_id: int,
    grid_px: int,
    detail_px: int,
) -> None:
    row = conn.execute(
        "SELECT storage_key, content_hash, media_type FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()
    if row is None:
        return
    # Files are named by their content, so the same photo in another account shares
    # them (§3.2c): they go only with the last photo that has these bytes.
    shared = conn.execute(
        "SELECT 1 FROM photos WHERE content_hash = ? AND id != ? LIMIT 1",
        (row["content_hash"], photo_id),
    ).fetchone()
    if shared is None:
        originals.delete(row["storage_key"])
        for px in (grid_px, detail_px):
            derived.delete(thumb_key(row["content_hash"], px))
        if row["media_type"] == "video":
            # A clip's sampled frames and browser copy (§8), made or not.
            for key in derived_video_keys(row["content_hash"]):
                derived.delete(key)
    # Virtual tables carry no foreign key, so clear them by rowid explicitly.
    clear_frame_vectors(conn, photo_id)
    conn.execute("DELETE FROM photo_vec WHERE rowid = ?", (photo_id,))
    conn.execute("DELETE FROM photo_fts WHERE rowid = ?", (photo_id,))
    # The row itself cascades photo_tags, photo_facets, jobs, group_photos, sources, faces.
    conn.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
