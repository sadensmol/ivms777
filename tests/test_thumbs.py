import io

import pytest
from PIL import Image

from ingest.thumbs import make_thumbnails, thumb_key
from storage.local import LocalStorage
from tests.factories import receive_clip
from tests.fixtures import make_clip, make_jpeg, process_library


def test_thumb_key_shards_by_hash_prefix():
    assert thumb_key("abcdef1234", 320) == "ab/abcdef1234_320.jpg"


def test_makes_both_sizes_and_returns_grid_key(tmp_path):
    source = make_jpeg(tmp_path / "src.jpg", size=(2000, 1000))
    derived = LocalStorage(tmp_path / "thumbs")

    key = make_thumbnails(source, "abcdef1234", derived, grid_px=320, detail_px=1600)

    assert key == thumb_key("abcdef1234", 320)
    assert derived.exists(thumb_key("abcdef1234", 320))
    assert derived.exists(thumb_key("abcdef1234", 1600))


def test_thumbnail_fits_inside_the_box_and_keeps_aspect(tmp_path):
    source = make_jpeg(tmp_path / "src.jpg", size=(2000, 1000))
    derived = LocalStorage(tmp_path / "thumbs")

    make_thumbnails(source, "hash1", derived, grid_px=320, detail_px=1600)

    with Image.open(io.BytesIO(derived.read(thumb_key("hash1", 320)))) as image:
        assert max(image.size) <= 320
        assert image.size == (320, 160)


def test_small_source_is_not_upscaled(tmp_path):
    source = make_jpeg(tmp_path / "small.jpg", size=(50, 40))
    derived = LocalStorage(tmp_path / "thumbs")

    make_thumbnails(source, "hash2", derived, grid_px=320, detail_px=1600)

    with Image.open(io.BytesIO(derived.read(thumb_key("hash2", 320)))) as image:
        assert image.size == (50, 40)


def test_unreadable_source_raises(tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    with pytest.raises(OSError):
        make_thumbnails(broken, "hash3", LocalStorage(tmp_path / "thumbs"), 320, 1600)


def test_backfill_thumbnails_enqueues_only_for_photos_without_one(conn):
    from ingest.jobs import stage_counts
    from ingest.thumbs import backfill_thumbnails
    from tests.factories import add_photo

    add_photo(conn, photo_id=1, content_hash="a")                  # no thumb_key -> needs one
    add_photo(conn, photo_id=2, content_hash="b", thumb_key="2.jpg")  # already has one
    assert backfill_thumbnails(conn) == 1
    assert stage_counts(conn, "thumbnail")["pending"] == 1
    backfill_thumbnails(conn)  # idempotent — no duplicate job
    assert stage_counts(conn, "thumbnail")["pending"] == 1


def _processed_clip_thumbnails(ctx, clip):
    result = receive_clip(ctx.conn, ctx.originals, clip, rel_path=f"Trip/{clip.name}")
    assert result.created is True
    process_library(ctx)
    row = ctx.conn.execute(
        "SELECT content_hash, thumb_key, media_type, duration_seconds FROM photos WHERE id = ?",
        (result.photo_id,),
    ).fetchone()
    assert row["thumb_key"] is not None
    detail_key = thumb_key(row["content_hash"], ctx.settings.thumb_detail_px)
    with Image.open(io.BytesIO(ctx.derived.read(row["thumb_key"]))) as grid:
        grid_size = grid.size
    with Image.open(io.BytesIO(ctx.derived.read(detail_key))) as poster:
        poster_size = poster.size
    return row, grid_size, poster_size


def test_a_processed_clip_gets_a_grid_thumbnail_a_poster_and_its_duration(
    media_ctx, color_models, tmp_path
):
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("red", "green", "blue"), 7.0)

    row, grid_size, poster_size = _processed_clip_thumbnails(media_ctx, clip)

    assert row["media_type"] == "video"
    assert row["duration_seconds"] == pytest.approx(21.0, abs=0.5)
    assert grid_size[0] > grid_size[1]
    assert poster_size[0] > poster_size[1]


def test_an_upright_phone_clip_gets_upright_thumbnails(media_ctx, color_models, tmp_path):
    clip = make_clip(tmp_path / "src" / "upright.mov", ("blue",), 3.0, rotation=90)

    _, grid_size, poster_size = _processed_clip_thumbnails(media_ctx, clip)

    assert grid_size[1] > grid_size[0]
    assert poster_size[1] > poster_size[0]
