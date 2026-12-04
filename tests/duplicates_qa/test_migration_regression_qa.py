"""An existing library gains the near-duplicate schema without losing a photo (TECH-73)."""

from db.connection import SCHEMA_VERSION, connect, migrate

PHOTOS_BEFORE_TECH_73 = """
CREATE TABLE photos (
  id              INTEGER PRIMARY KEY,
  owner_id        INTEGER NOT NULL,
  content_hash    TEXT NOT NULL,
  storage_key     TEXT NOT NULL,
  phash           TEXT,
  bytes           INTEGER,
  width           INTEGER,
  height          INTEGER,
  shot_at         TEXT,
  camera          TEXT,
  lens            TEXT,
  gps_lat         REAL,
  gps_lon         REAL,
  thumb_key       TEXT,
  caption         TEXT,
  caption_model   TEXT,
  ai_title        TEXT,
  ai_description  TEXT,
  caption_vec     BLOB,
  embedding_model TEXT,
  faces_scan      TEXT,
  exif_json       TEXT,
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL,
  UNIQUE(owner_id, content_hash)
)
"""
CONTENT_HASH = "ab" * 32
NOW = "2026-01-01T00:00:00"


def test_migrating_a_library_from_before_near_duplicates_adds_the_schema_and_keeps_photos(
    tmp_path,
):
    conn = connect(tmp_path / "library.db")
    conn.execute(PHOTOS_BEFORE_TECH_73)
    conn.execute(
        "INSERT INTO photos(id, owner_id, content_hash, storage_key, created_at, updated_at)"
        " VALUES (7, 1, ?, 'ab/key.jpg', ?, ?)",
        (CONTENT_HASH, NOW, NOW),
    )
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    migrate(conn)
    migrate(conn)

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
    assert "duplicate_of" in columns
    indexes = {row["name"] for row in conn.execute("PRAGMA index_list(photos)")}
    assert "photos_duplicate_of" in indexes
    assert conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'photo_removals'"
    ).fetchone() is not None
    kept = conn.execute("SELECT content_hash, duplicate_of FROM photos WHERE id = 7").fetchone()
    assert kept["content_hash"] == CONTENT_HASH
    assert kept["duplicate_of"] is None
    foreign_keys = conn.execute("PRAGMA foreign_key_list(photos)").fetchall()
    assert any(
        key["from"] == "duplicate_of" and key["table"] == "photos"
        and key["on_delete"] == "SET NULL"
        for key in foreign_keys
    )
