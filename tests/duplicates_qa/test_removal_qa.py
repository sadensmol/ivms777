"""AC6: the worker drains a removal request like a folder deletion and regroups (TECH-73)."""

from albums.memory_store import Memory, read_memories, replace_memories
from embedding.store import write_vector
from ingest.pipeline import drain_pass
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab
from tests.duplicates_qa.support import (
    DETAIL_PX,
    GRID_PX,
    OWNER,
    bits,
    content_hash_of,
    duplicate_of,
    jpeg,
    library_photo,
    link,
    models_down,
    require_duplicate_schema,
    scene,
    store_original,
    store_thumbnails,
    unit_vector,
)
from web.app import VOCAB_PATH

NOW = "2026-12-02T00:00:00"


def test_the_worker_removes_the_requested_photo_and_regroups_the_rest(ctx, monkeypatch):
    models_down(monkeypatch)
    conn = ctx.conn
    removed = library_photo(conn, "a1", phash=bits(0), pixels=(4000, 3000), caption="x")
    next_main = library_photo(conn, "a2", phash=bits(4), pixels=(3000, 2000), caption="x")
    member = library_photo(conn, "a3", phash=bits(8), pixels=(2000, 1500), caption="x")
    link(conn, next_main, removed)
    link(conn, member, removed)
    data = jpeg(scene(2))
    store_thumbnails(ctx, removed, data)
    original = store_original(ctx, removed, data)
    removed_hash = content_hash_of(conn, removed)
    write_vector(conn, removed, unit_vector(0))
    conn.execute("INSERT INTO photo_fts(rowid, caption, tags_text) VALUES (?, 'x', '')", (removed,))
    replace_memories(conn, OWNER, [
        Memory("Only the removed one", "gone", [removed], "sig"),
        Memory("Mixed", "stays", [removed, next_main], "sig"),
    ])
    require_duplicate_schema(conn)
    conn.execute(
        "INSERT INTO photo_removals(owner_id, photo_id, requested_at) VALUES (?, ?, ?)",
        (OWNER, removed, NOW),
    )

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (removed,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM photo_vec WHERE rowid = ?", (removed,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM photo_fts WHERE rowid = ?", (removed,)).fetchone() is None
    assert conn.execute("SELECT COUNT(*) FROM photo_removals").fetchone()[0] == 0
    assert not ctx.originals.exists(original)
    assert not ctx.derived.exists(thumb_key(removed_hash, GRID_PX))
    assert not ctx.derived.exists(thumb_key(removed_hash, DETAIL_PX))
    memories = {memory.title: memory for memory in read_memories(conn, OWNER)}
    assert "Only the removed one" not in memories
    assert memories["Mixed"].photo_ids == [next_main]
    assert duplicate_of(conn, next_main) is None
    assert duplicate_of(conn, member) == next_main
