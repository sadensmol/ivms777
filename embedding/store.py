import sqlite3
import uuid

from db.settings import delete_setting, get_setting, set_setting
from embedding.vectors import from_blob, to_blob

_REVISION_KEY = "image_vectors_revision"


def write_vector(conn: sqlite3.Connection, photo_id: int, vector: list[float]) -> None:
    # rowid == photos.id, so a delete-then-insert keeps re-embeds idempotent.
    conn.execute("DELETE FROM photo_vec WHERE rowid = ?", (photo_id,))
    conn.execute(
        "INSERT INTO photo_vec(rowid, embedding) VALUES (?, ?)", (photo_id, to_blob(vector))
    )
    row = conn.execute("SELECT owner_id FROM photos WHERE id = ?", (photo_id,)).fetchone()
    if row is not None:
        delete_setting(conn, row["owner_id"], "duplicates_signature")
        set_setting(conn, row["owner_id"], _REVISION_KEY, uuid.uuid4().hex)


def vectors_revision(conn: sqlite3.Connection, owner_id: int) -> str | None:
    """A token that changes on every image-vector write of the owner, so a caller notices
    a re-embed without reading the vectors. None until the owner's first write."""
    return get_setting(conn, owner_id, _REVISION_KEY)


def write_frame_vector(conn: sqlite3.Connection, frame_id: int, vector: list[float]) -> None:
    # rowid == video_frames.id, so a re-embed replaces the frame's vector.
    conn.execute("DELETE FROM video_frame_vec WHERE rowid = ?", (frame_id,))
    conn.execute(
        "INSERT INTO video_frame_vec(rowid, embedding) VALUES (?, ?)", (frame_id, to_blob(vector))
    )


def read_vector(conn: sqlite3.Connection, photo_id: int) -> list[float] | None:
    row = conn.execute(
        "SELECT embedding FROM photo_vec WHERE rowid = ?", (photo_id,)
    ).fetchone()
    return from_blob(row["embedding"]) if row is not None else None


def read_vectors(conn: sqlite3.Connection, ids: list[int]) -> dict[int, list[float]]:
    """Every listed photo's image vector, batched — mirrors `all_caption_vectors`
    so a caller scoring several candidates (e.g. `similar_photos`) never issues
    one query per id."""
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    return {
        row["rowid"]: from_blob(row["embedding"])
        for row in conn.execute(
            f"SELECT rowid, embedding FROM photo_vec WHERE rowid IN ({placeholders})", ids
        )
    }


def write_caption_vector(conn: sqlite3.Connection, photo_id: int, vector: list[float]) -> None:
    """Store the caption's text embedding on the photo (§9). Kept as a BLOB on
    `photos` rather than a vec0 table so it tolerates whatever dimension the text
    model uses; similarity is a bounded in-Python scan at this scale."""
    conn.execute("UPDATE photos SET caption_vec = ? WHERE id = ?", (to_blob(vector), photo_id))


def read_caption_vector(conn: sqlite3.Connection, photo_id: int) -> list[float] | None:
    row = conn.execute("SELECT caption_vec FROM photos WHERE id = ?", (photo_id,)).fetchone()
    return from_blob(row["caption_vec"]) if row and row["caption_vec"] is not None else None


def all_caption_vectors(conn: sqlite3.Connection, owner_id: int) -> dict[int, list[float]]:
    """Every owner photo's caption vector, for the similar-photos caption scan."""
    return {
        row["id"]: from_blob(row["caption_vec"])
        for row in conn.execute(
            "SELECT id, caption_vec FROM photos WHERE owner_id = ? AND caption_vec IS NOT NULL",
            (owner_id,),
        )
    }


def knn(
    conn: sqlite3.Connection,
    owner_id: int,
    vector: list[float],
    k: int,
    exclude_id: int | None = None,
) -> list[tuple[int, float]]:
    """Nearest photo ids to `vector`, owner-scoped, nearest first.

    sqlite-vec's KNN is not itself owner-aware, so it over-fetches and the join to
    `photos` applies the owner filter. At this scale that is comfortably fast.

    A clip is also found by any of its sampled frames (design §9): its distance is
    its nearest frame's, and it takes one place in the result however many frames
    match. Frames are scanned per owner, never through a global top-k, so another
    account's many frames cannot crowd this owner's out before the owner filter.
    """
    rows = conn.execute(
        "SELECT v.rowid AS photo_id, v.distance AS distance"
        " FROM photo_vec v JOIN photos p ON p.id = v.rowid"
        " WHERE v.embedding MATCH ? AND k = ? AND p.owner_id = ?",
        (to_blob(vector), k + (1 if exclude_id else 0) + 32, owner_id),
    ).fetchall()
    nearest: dict[int, float] = {row["photo_id"]: row["distance"] for row in rows}
    for row in conn.execute(
        "SELECT f.photo_id AS photo_id, MIN(vec_distance_l2(v.embedding, ?)) AS distance"
        " FROM video_frame_vec v JOIN video_frames f ON f.id = v.rowid"
        " JOIN photos p ON p.id = f.photo_id WHERE p.owner_id = ? GROUP BY f.photo_id",
        (to_blob(vector), owner_id),
    ):
        if row["distance"] < nearest.get(row["photo_id"], float("inf")):
            nearest[row["photo_id"]] = row["distance"]
    hits = sorted(
        ((pid, distance) for pid, distance in nearest.items() if pid != exclude_id),
        key=lambda hit: (hit[1], hit[0]),
    )
    return hits[:k]
