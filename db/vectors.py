"""The image-vector tables' declared width, and how it changes (design §4.1, §6).

`video_frame_vec` holds the vectors of sampled clip frames from the same image model,
so it always has the width of `photo_vec` and is rebuilt with it.


`photo_vec` is a `sqlite-vec` virtual table with a FIXED width, and that width is
the selected `image_embed` model's `dim`. Vectors from two different encoders are
not comparable — not even loosely — so a switch to a model of a different width
**drops and recreates** the table rather than migrating it, and the embed stage is
requeued to refill it. That is the only honest option: keeping the old rows would
leave every KNN query silently ranking against a space the query no longer lives in.
"""

import re
import sqlite3

_DECLARED = re.compile(r"float\[(\d+)\]")


VECTOR_TABLES = ("photo_vec", "video_frame_vec")


def vec_dim(conn: sqlite3.Connection, table: str = "photo_vec") -> int | None:
    """The width `table` is declared with, or None when it does not exist."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    if row is None or not row["sql"]:
        return None
    match = _DECLARED.search(row["sql"])
    return int(match.group(1)) if match else None


def ensure_vec_dim(conn: sqlite3.Connection, dim: int) -> bool:
    """Make every image-vector table `dim` wide. Returns True when stored vectors were
    dropped. An empty table made by the schema script at its default width is only
    resized: nothing was indexed into it, so nothing needs embedding again."""
    dropped = False
    for table in VECTOR_TABLES:
        current = vec_dim(conn, table)
        if current == dim:
            continue
        if current is not None:
            held = conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None
            dropped = dropped or held or table == "photo_vec"
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0(embedding float[{dim}])")
    return dropped
