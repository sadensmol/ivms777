from contextlib import suppress
from pathlib import Path

from albums.memory_store import Memory, read_memories, replace_memories
from db.connection import connect
from embedding.fakes import FakeEmbedder
from embedding.store import read_caption_vector, write_caption_vector, write_vector
from ingest.folders import (
    enqueue_folder_deletion,
    list_folders,
    process_folder_deletions,
)
from ingest.thumbs import thumb_key
from ingest.video import playback_key, video_prepare_handler
from ingest.worker import drain
from search.semantic import search_photos
from storage.keys import content_key
from storage.local import LocalStorage
from tests.factories import add_photo, add_upload, receive_clip
from tests.fixtures import make_clip, process_library, sha


def _storages(tmp_path):
    return LocalStorage(tmp_path / "orig"), LocalStorage(tmp_path / "thumbs")


def test_delete_folder_removes_its_photos_and_all_metadata(conn, tmp_path):
    originals, derived = _storages(tmp_path)
    up = add_upload(conn, root_label="Trip")
    h = "aa" * 32
    pid = add_photo(conn, content_hash=h, sources=("Trip/a.jpg",), upload_id=up,
                    thumb_key=thumb_key(h, 320), caption="a dog")
    write_vector(conn, pid, FakeEmbedder().embed_texts(["x"])[0])
    write_caption_vector(conn, pid, [1.0, 0.0])
    conn.execute("INSERT INTO tags(dimension, label) VALUES ('subject', 'dog')")
    tid = conn.execute("SELECT id FROM tags WHERE label = 'dog'").fetchone()["id"]
    conn.execute("INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 1.0, 'siglip')", (pid, tid))
    conn.execute("INSERT INTO photo_facets(photo_id, key, value_text) VALUES (?, 'year', '2024')", (pid,))
    conn.execute("INSERT INTO photo_fts(rowid, caption, tags_text) VALUES (?, 'a dog', 'dog')", (pid,))
    conn.execute("INSERT INTO jobs(photo_id, stage, status, updated_at) VALUES (?, 'caption', 'done', 'n')", (pid,))
    originals.write(content_key(h, ".jpg"), b"orig")
    derived.write(thumb_key(h, 320), b"t")
    derived.write(thumb_key(h, 1600), b"t")

    enqueue_folder_deletion(conn, 1, "Trip")
    assert process_folder_deletions(conn, originals, derived, 1, 320, 1600) == 1

    gone = lambda sql, *p: conn.execute(sql, p).fetchone() is None
    assert gone("SELECT 1 FROM photos WHERE id = ?", pid)
    assert gone("SELECT 1 FROM photo_tags WHERE photo_id = ?", pid)
    assert gone("SELECT 1 FROM photo_facets WHERE photo_id = ?", pid)
    assert gone("SELECT 1 FROM jobs WHERE photo_id = ?", pid)
    assert gone("SELECT 1 FROM photo_vec WHERE rowid = ?", pid)
    assert gone("SELECT 1 FROM photo_fts WHERE rowid = ?", pid)
    assert gone("SELECT 1 FROM photo_sources WHERE photo_id = ?", pid)
    assert gone("SELECT 1 FROM uploads WHERE id = ?", up)
    assert gone("SELECT 1 FROM folder_deletions")            # outbox drained
    assert not originals.exists(content_key(h, ".jpg"))       # storage cleaned
    assert not derived.exists(thumb_key(h, 320))
    assert not derived.exists(thumb_key(h, 1600))
    assert read_caption_vector(conn, pid) is None


def test_delete_folder_keeps_a_photo_shared_with_another_folder(conn, tmp_path):
    originals, derived = _storages(tmp_path)
    up_a, up_b = add_upload(conn, root_label="A"), add_upload(conn, root_label="B")
    h = "bb" * 32
    pid = add_photo(conn, content_hash=h, thumb_key=thumb_key(h, 320))
    for up, path in ((up_a, "A/x.jpg"), (up_b, "B/x.jpg")):
        conn.execute(
            "INSERT INTO photo_sources(photo_id, upload_id, rel_path, filename)"
            " VALUES (?, ?, ?, 'x.jpg')", (pid, up, path))

    enqueue_folder_deletion(conn, 1, "A")
    process_folder_deletions(conn, originals, derived, 1, 320, 1600)

    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (pid,)).fetchone() is not None
    remaining = [r["rel_path"] for r in conn.execute(
        "SELECT rel_path FROM photo_sources WHERE photo_id = ?", (pid,))]
    assert remaining == ["B/x.jpg"]                          # only B's path kept
    assert conn.execute("SELECT 1 FROM uploads WHERE id = ?", (up_a,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM uploads WHERE id = ?", (up_b,)).fetchone() is not None


def test_delete_folder_keeps_the_files_another_account_still_uses(conn, tmp_path):
    originals, derived = _storages(tmp_path)
    h = "cc" * 32
    owner_a, owner_b = 1, 2
    up_a = add_upload(conn, owner_id=owner_a, root_label="Trip")
    up_b = add_upload(conn, owner_id=owner_b, root_label="Trip")
    kept = add_photo(conn, owner_id=owner_a, content_hash=h, sources=("Trip/a.jpg",),
                     upload_id=up_a, thumb_key=thumb_key(h, 320))
    gone = add_photo(conn, owner_id=owner_b, content_hash=h, sources=("Trip/a.jpg",),
                     upload_id=up_b, thumb_key=thumb_key(h, 320))
    originals.write(content_key(h, ".jpg"), b"orig")
    derived.write(thumb_key(h, 320), b"t")
    derived.write(thumb_key(h, 1600), b"t")

    enqueue_folder_deletion(conn, owner_b, "Trip")
    process_folder_deletions(conn, originals, derived, owner_b, 320, 1600)

    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (gone,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (kept,)).fetchone() is not None
    assert originals.exists(content_key(h, ".jpg"))
    assert derived.exists(thumb_key(h, 320))
    assert derived.exists(thumb_key(h, 1600))


def test_delete_folder_prunes_a_memory_left_empty_and_keeps_a_surviving_one(conn, tmp_path):
    originals, derived = _storages(tmp_path)
    up_trip = add_upload(conn, root_label="Trip")
    up_keep = add_upload(conn, root_label="Keep")
    trip = [add_photo(conn, content_hash=f"a{i}" * 32, sources=(f"Trip/{i}.jpg",),
                      upload_id=up_trip, thumb_key=thumb_key(f"a{i}" * 32, 320)) for i in range(2)]
    keep = add_photo(conn, content_hash="bb" * 32, sources=("Keep/k.jpg",),
                     upload_id=up_keep, thumb_key=thumb_key("bb" * 32, 320))
    replace_memories(conn, 1, [
        Memory("Trip only", "gone", trip, "sig"),          # every photo from Trip -> empties
        Memory("Mixed", "stays", [keep, *trip], "sig"),    # keeps one surviving photo
    ])

    enqueue_folder_deletion(conn, 1, "Trip")
    process_folder_deletions(conn, originals, derived, 1, 320, 1600)

    titles = {m.title: m for m in read_memories(conn, 1)}
    assert "Trip only" not in titles                       # empty memory pruned
    assert titles["Mixed"].photo_ids == [keep]             # survivor kept, dead ids dropped
    fts = conn.execute("SELECT name FROM memory_fts").fetchall()
    assert {r["name"] for r in fts} == {"Mixed"}           # fts rebuilt in lockstep


def test_list_folders_reports_counts_and_deleting_flag(conn):
    up_a, up_b = add_upload(conn, root_label="A"), add_upload(conn, root_label="B")
    add_photo(conn, content_hash="c" * 64, sources=("A/1.jpg",), upload_id=up_a)
    add_photo(conn, content_hash="d" * 64, sources=("B/1.jpg",), upload_id=up_b)
    enqueue_folder_deletion(conn, 1, "A")
    by_name = {f["name"]: f for f in list_folders(conn, 1)}
    assert by_name["A"]["photos"] == 1 and by_name["A"]["deleting"] is True
    assert by_name["B"]["photos"] == 1 and by_name["B"]["deleting"] is False


def test_delete_folder_removes_the_faces_and_the_groups_left_empty(conn, tmp_path):
    from tests.factories import add_face, add_face_group

    originals, derived = _storages(tmp_path)
    up_trip, up_keep = add_upload(conn, root_label="Trip"), add_upload(conn, root_label="Keep")
    gone = add_photo(conn, content_hash="e1" * 32, sources=("Trip/a.jpg",), upload_id=up_trip)
    shared = add_photo(conn, content_hash="e2" * 32, sources=("Trip/b.jpg",), upload_id=up_trip)
    conn.execute("INSERT INTO photo_sources(photo_id, upload_id, rel_path, filename)"
                 " VALUES (?, ?, 'Keep/b.jpg', 'b.jpg')", (shared, up_keep))
    emptied = add_face_group(conn)
    survivor = add_face_group(conn)
    lost = add_face(conn, photo_id=gone, group_id=emptied, vector=(1.0, 0.0))
    add_face(conn, photo_id=gone, group_id=survivor, vector=(0.0, 1.0))
    kept = add_face(conn, photo_id=shared, group_id=survivor, vector=(0.0, 1.0))

    enqueue_folder_deletion(conn, 1, "Trip")
    process_folder_deletions(conn, originals, derived, 1, 320, 1600)

    faces = [r["id"] for r in conn.execute("SELECT id FROM faces ORDER BY id")]
    groups = [r["id"] for r in conn.execute("SELECT id FROM face_groups ORDER BY id")]
    assert lost not in faces
    assert faces == [kept]
    assert groups == [survivor]


def test_pruning_deletes_only_the_owners_groups_with_no_face(conn):
    from ingest.people import prune_empty_groups
    from tests.factories import add_face, add_face_group

    photo = add_photo(conn, content_hash="f1" * 32)
    empty_mine = add_face_group(conn, owner_id=1)
    full_mine = add_face_group(conn, owner_id=1)
    empty_theirs = add_face_group(conn, owner_id=2)
    add_face(conn, photo_id=photo, group_id=full_mine, vector=(1.0, 0.0))

    assert prune_empty_groups(conn, 1) == 1

    groups = {r["id"] for r in conn.execute("SELECT id FROM face_groups")}
    assert empty_mine not in groups
    assert groups == {full_mine, empty_theirs}


def _derived_of(ctx, content_hash):
    return [key for key in ctx.derived.iter_keys() if content_hash in key]


def _frames(ctx, photo_id):
    return ctx.conn.execute(
        "SELECT count(*) FROM video_frames WHERE photo_id = ?", (photo_id,)
    ).fetchone()[0]


def test_delete_folder_removes_its_clip_and_every_derivative_but_not_the_source_file(
    media_ctx, color_models, tmp_path
):
    source = make_clip(tmp_path / "disk" / "Trip" / "clip.mov", ("red", "blue"), 7.0)
    on_disk = source.read_bytes()
    result = receive_clip(media_ctx.conn, media_ctx.originals, source, rel_path="Trip/clip.mov")
    assert result.created is True
    process_library(media_ctx)
    assert _derived_of(media_ctx, sha(on_disk))
    assert _frames(media_ctx, result.photo_id) == 2

    enqueue_folder_deletion(media_ctx.conn, 1, "Trip")
    process_library(media_ctx)

    conn = media_ctx.conn
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (result.photo_id,)).fetchone() is None
    assert _frames(media_ctx, result.photo_id) == 0
    assert conn.execute("SELECT count(*) FROM video_frame_vec").fetchone()[0] == 0
    assert conn.execute("SELECT 1 FROM folder_deletions").fetchone() is None
    assert list(media_ctx.originals.iter_keys()) == []
    assert _derived_of(media_ctx, sha(on_disk)) == []
    assert source.read_bytes() == on_disk


def test_delete_folder_keeps_a_clip_and_its_derivatives_another_account_still_holds(
    media_ctx, color_models, tmp_path
):
    source = make_clip(tmp_path / "disk" / "Trip" / "clip.mov", ("red", "blue"), 7.0)
    content_hash = sha(source.read_bytes())
    gone = receive_clip(media_ctx.conn, media_ctx.originals, source, rel_path="Trip/clip.mov")
    kept = receive_clip(
        media_ctx.conn, media_ctx.originals, source, rel_path="Trip/clip.mov", owner_id=2
    )
    assert (gone.created, kept.created) == (True, True)
    process_library(media_ctx)
    derived_before = _derived_of(media_ctx, content_hash)

    enqueue_folder_deletion(media_ctx.conn, 1, "Trip")
    process_library(media_ctx)

    conn = media_ctx.conn
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (gone.photo_id,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (kept.photo_id,)).fetchone()
    assert len(list(media_ctx.originals.iter_keys())) == 1
    assert derived_before
    assert _derived_of(media_ctx, content_hash) == derived_before
    assert _frames(media_ctx, kept.photo_id) == 2
    assert search_photos(conn, FakeEmbedder(), 2, "blue", 5) == [kept.photo_id]


class _DeleteFolderOnPublish(LocalStorage):
    def __init__(self, root: Path, key: str, delete_folder) -> None:
        super().__init__(root)
        self.key = key
        self.delete_folder = delete_folder

    def write_file(self, key: str, source: Path) -> None:
        if key == self.key:
            self.delete_folder()
        super().write_file(key, source)


class _FailFirstClipDelete(LocalStorage):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.failed = False

    def delete(self, key: str) -> None:
        if key.startswith("video/") and not self.failed:
            self.failed = True
            raise OSError("disk went away")
        super().delete(key)


def test_a_folder_deleted_while_its_clip_was_prepared_leaves_no_clip_files_or_frames(
    media_ctx, settings, tmp_path
):
    source = make_clip(tmp_path / "disk" / "Trip" / "clip.mov", ("red", "blue"), 7.0)
    content_hash = sha(source.read_bytes())
    result = receive_clip(media_ctx.conn, media_ctx.originals, source, rel_path="Trip/clip.mov")
    assert result.created is True

    def delete_folder():
        other = connect(settings.db_path)
        enqueue_folder_deletion(other, 1, "Trip")
        process_folder_deletions(other, media_ctx.originals, media_ctx.derived, 1, 320, 1600)
        other.close()

    derived = _DeleteFolderOnPublish(
        media_ctx.derived.root, playback_key(content_hash), delete_folder
    )
    drain(
        media_ctx.conn,
        {"video_prepare": video_prepare_handler(media_ctx.originals, derived, 320)},
        ("video_prepare",),
    )

    conn = media_ctx.conn
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (result.photo_id,)).fetchone() is None
    assert conn.execute("SELECT count(*) FROM video_frames").fetchone()[0] == 0
    assert _derived_of(media_ctx, content_hash) == []
    assert list(media_ctx.originals.iter_keys()) == []


def test_a_folder_cleanup_that_fails_halfway_finishes_on_the_next_pass(
    media_ctx, color_models, tmp_path
):
    source = make_clip(tmp_path / "disk" / "Trip" / "clip.mov", ("red", "blue"), 7.0)
    on_disk = source.read_bytes()
    content_hash = sha(on_disk)
    result = receive_clip(media_ctx.conn, media_ctx.originals, source, rel_path="Trip/clip.mov")
    process_library(media_ctx)
    conn = media_ctx.conn
    enqueue_folder_deletion(conn, 1, "Trip")

    with suppress(OSError):
        process_folder_deletions(
            conn, media_ctx.originals, _FailFirstClipDelete(media_ctx.derived.root), 1, 320, 1600
        )
    assert conn.execute("SELECT 1 FROM folder_deletions").fetchone() is not None
    process_library(media_ctx)

    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (result.photo_id,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM folder_deletions").fetchone() is None
    assert conn.execute("SELECT 1 FROM uploads WHERE root_label = 'Trip'").fetchone() is None
    assert conn.execute("SELECT count(*) FROM video_frames").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM video_frame_vec").fetchone()[0] == 0
    assert _derived_of(media_ctx, content_hash) == []
    assert list(media_ctx.originals.iter_keys()) == []
    assert source.read_bytes() == on_disk
