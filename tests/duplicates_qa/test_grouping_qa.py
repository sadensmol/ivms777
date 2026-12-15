"""AC1-AC3: the worker hashes every photo and groups near-duplicates (TECH-73)."""

import numpy as np

from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab
from tests.duplicates_qa.support import (
    HEX16,
    bits,
    burst_frame,
    duplicate_of,
    embed_pair,
    jpeg,
    library_photo,
    models_down,
    scene,
    store_thumbnails,
)
from web.app import VOCAB_PATH

SEED = 2
ZERO = bits(0)
ONES = "f" * 16


def _pass(ctx) -> None:
    drain_pass(ctx, load_vocab(VOCAB_PATH))


def _phash(ctx, photo_id: int) -> str | None:
    return ctx.conn.execute("SELECT phash FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]


def _hashed_photo(ctx, tag: str, data: bytes, **columns) -> int:
    photo_id = library_photo(ctx.conn, tag, **columns)
    store_thumbnails(ctx, photo_id, data)
    return photo_id


def test_a_worker_pass_hashes_every_thumbnailed_photo_without_a_model(ctx, monkeypatch):
    models_down(monkeypatch)
    picture = scene(SEED)
    first = _hashed_photo(ctx, "a1", jpeg(picture))
    same_picture = _hashed_photo(ctx, "a2", jpeg(picture))
    other = _hashed_photo(ctx, "a3", jpeg(scene(SEED + 100)))

    _pass(ctx)

    hashes = {photo_id: _phash(ctx, photo_id) for photo_id in (first, same_picture, other)}
    for photo_id, value in hashes.items():
        assert value is not None and HEX16.fullmatch(value), (photo_id, value)
    assert hashes[first] == hashes[same_picture]
    assert hashes[first] != hashes[other]


def test_a_broken_thumbnail_is_skipped_and_the_rest_are_hashed(ctx, monkeypatch):
    models_down(monkeypatch)
    broken = _hashed_photo(ctx, "b1", b"not a jpeg at all")
    good = _hashed_photo(ctx, "b2", jpeg(scene(SEED)))

    _pass(ctx)

    good_hash = _phash(ctx, good)
    assert good_hash is not None and HEX16.fullmatch(good_hash)
    assert _phash(ctx, broken) is None


def test_two_frames_of_a_burst_are_grouped_and_a_mirrored_frame_is_not(ctx, monkeypatch):
    models_down(monkeypatch)
    picture = scene(SEED)
    main = _hashed_photo(ctx, "c1", jpeg(picture, quality=92), pixels=(4000, 3000))
    burst = _hashed_photo(ctx, "c2", jpeg(burst_frame(picture), quality=70), pixels=(3000, 2000))
    mirrored = _hashed_photo(
        ctx, "c3", jpeg(np.ascontiguousarray(picture[:, ::-1]), quality=92), pixels=(3000, 2000)
    )

    _pass(ctx)

    assert duplicate_of(ctx.conn, burst) == main
    assert duplicate_of(ctx.conn, main) is None
    assert duplicate_of(ctx.conn, mirrored) is None


def test_hash_distance_ten_groups_and_eleven_does_not(ctx, monkeypatch):
    models_down(monkeypatch)
    near_main = library_photo(ctx.conn, "d1", phash=ZERO, pixels=(4000, 3000))
    ten_bits = library_photo(ctx.conn, "d2", phash=bits(10), pixels=(3000, 2000))
    far_main = library_photo(ctx.conn, "d3", phash=ONES, pixels=(4000, 3000))
    eleven_bits = library_photo(ctx.conn, "d4", phash=bits(53, high=True), pixels=(3000, 2000))

    _pass(ctx)

    assert duplicate_of(ctx.conn, ten_bits) == near_main
    assert duplicate_of(ctx.conn, eleven_bits) is None
    assert duplicate_of(ctx.conn, far_main) is None


def test_close_hashes_with_an_image_cosine_below_the_bar_are_not_grouped(ctx, monkeypatch):
    models_down(monkeypatch)
    alike_main = library_photo(ctx.conn, "e1", phash=ZERO, pixels=(4000, 3000))
    alike = library_photo(ctx.conn, "e2", phash=bits(2), pixels=(3000, 2000))
    embed_pair(ctx.conn, alike_main, alike, 0.95)
    unlike_main = library_photo(ctx.conn, "e3", phash=ONES, pixels=(4000, 3000))
    unlike = library_photo(ctx.conn, "e4", phash=bits(62, high=True), pixels=(3000, 2000))
    embed_pair(ctx.conn, unlike_main, unlike, 0.85)

    _pass(ctx)

    assert duplicate_of(ctx.conn, alike) == alike_main
    assert duplicate_of(ctx.conn, unlike) is None


def test_the_photo_with_the_most_pixels_is_the_main_photo(ctx, monkeypatch):
    models_down(monkeypatch)
    small = library_photo(ctx.conn, "f1", phash=ZERO, pixels=(1000, 750), size_bytes=9_000_000)
    large = library_photo(ctx.conn, "f2", phash=ZERO, pixels=(4000, 3000), size_bytes=1_000)
    medium = library_photo(ctx.conn, "f3", phash=ZERO, pixels=(2000, 1500))

    _pass(ctx)

    assert duplicate_of(ctx.conn, large) is None
    assert duplicate_of(ctx.conn, small) == large
    assert duplicate_of(ctx.conn, medium) == large


def test_equal_pixels_pick_the_most_bytes_then_the_lowest_id(ctx, monkeypatch):
    models_down(monkeypatch)
    lighter = library_photo(ctx.conn, "g1", phash=ZERO, size_bytes=1_000)
    heavier = library_photo(ctx.conn, "g2", phash=ZERO, size_bytes=2_000)
    first_twin = library_photo(ctx.conn, "g3", phash=ONES, size_bytes=5_000)
    second_twin = library_photo(ctx.conn, "g4", phash=ONES, size_bytes=5_000)

    _pass(ctx)

    assert duplicate_of(ctx.conn, heavier) is None
    assert duplicate_of(ctx.conn, lighter) == heavier
    assert duplicate_of(ctx.conn, first_twin) is None
    assert duplicate_of(ctx.conn, second_twin) == first_twin


def test_a_member_matches_its_main_photo_directly_so_no_chain_forms(ctx, monkeypatch):
    models_down(monkeypatch)
    main = library_photo(ctx.conn, "h1", phash=ZERO, pixels=(4000, 3000))
    middle = library_photo(ctx.conn, "h2", phash=bits(8), pixels=(3000, 2000))
    far_end = library_photo(ctx.conn, "h3", phash=bits(16), pixels=(2000, 1500))

    _pass(ctx)

    assert duplicate_of(ctx.conn, middle) == main
    assert duplicate_of(ctx.conn, far_end) is None


def test_a_new_embedding_regroups_on_the_next_pass(ctx, monkeypatch):
    models_down(monkeypatch)
    main = library_photo(ctx.conn, "i1", phash=ZERO, pixels=(4000, 3000))
    member = library_photo(ctx.conn, "i2", phash=bits(2), pixels=(3000, 2000))
    _pass(ctx)
    assert duplicate_of(ctx.conn, member) == main

    embed_pair(ctx.conn, main, member, 0.5)
    _pass(ctx)

    assert duplicate_of(ctx.conn, member) is None
