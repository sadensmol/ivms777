"""Near-duplicates (design §6.1): the hash, the group lookup, the regroup signature and
the removal requests."""

import numpy as np
import pytest
from PIL import Image

from db.connection import migrate
from ingest.duplicates import (
    DuplicateRule,
    duplicate_group,
    hash_distance,
    likeness_percent,
    perceptual_hash,
    regroup_duplicates,
)
from ingest.folders import PhotoRemovalRefused, request_group_removal, request_photo_removal
from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab
from tests.factories import add_photo
from web.app import VOCAB_PATH
from web.deps import build_context

OWNER = 1
RULE = DuplicateRule(phash_max=10, image_min=0.90)
ZERO = "0" * 16
EIGHT_BITS = "00000000000000ff"


def _gradient(width: int = 200, height: int = 150) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    pixels = ((x * 255 / width + y * 64 / height) % 256).astype(np.uint8)
    return Image.fromarray(pixels)


def _photo(conn, tag: str, *, phash: str | None = ZERO, pixels: int = 1000, **columns) -> int:
    return add_photo(conn, content_hash=f"{tag:0>64}", phash=phash, width=pixels, height=1,
                     **columns)


def test_the_hash_is_sixteen_hex_characters_and_stable():
    image = _gradient()

    value = perceptual_hash(image)

    assert len(value) == 16
    int(value, 16)
    assert perceptual_hash(image.copy()) == value


def test_a_resized_copy_is_close_and_a_mirrored_one_is_far():
    image = _gradient()

    resized = perceptual_hash(image.resize((100, 75)))
    mirrored = perceptual_hash(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

    assert hash_distance(perceptual_hash(image), resized) <= RULE.phash_max
    assert hash_distance(perceptual_hash(image), mirrored) > RULE.phash_max


def test_likeness_is_the_share_of_equal_bits():
    assert likeness_percent(ZERO, ZERO) == 100.0
    assert likeness_percent(ZERO, EIGHT_BITS) == 87.5


def test_the_group_lists_the_main_photo_first_then_members_by_id(conn):
    main = _photo(conn, "a1", pixels=4000)
    second = _photo(conn, "a2")
    first = _photo(conn, "a3")
    alone = _photo(conn, "a4", phash="f" * 16)
    regroup_duplicates(conn, OWNER, RULE)

    assert duplicate_group(conn, OWNER, first) == [main, second, first]
    assert duplicate_group(conn, OWNER, main) == [main, second, first]
    assert duplicate_group(conn, OWNER, alone) == []
    assert duplicate_group(conn, OWNER + 1, main) == []


def test_a_second_regroup_with_no_change_writes_nothing(conn):
    _photo(conn, "b1", pixels=4000)
    _photo(conn, "b2")

    assert regroup_duplicates(conn, OWNER, RULE) is True
    assert regroup_duplicates(conn, OWNER, RULE) is False


def test_deleting_a_main_photo_frees_its_members(conn):
    main = _photo(conn, "c1", pixels=4000)
    member = _photo(conn, "c2")
    regroup_duplicates(conn, OWNER, RULE)

    conn.execute("DELETE FROM photos WHERE id = ?", (main,))

    assert conn.execute(
        "SELECT duplicate_of FROM photos WHERE id = ?", (member,)
    ).fetchone()[0] is None


def test_migrating_twice_keeps_the_column_and_the_outbox(conn):
    migrate(conn)

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
    assert "duplicate_of" in columns
    assert conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'photo_removals'"
    ).fetchone() is not None


def test_removing_the_whole_group_keeps_the_main_photo(conn):
    main = _photo(conn, "d1", pixels=4000)
    member = _photo(conn, "d2")
    regroup_duplicates(conn, OWNER, RULE)

    request_group_removal(conn, OWNER, member)
    request_group_removal(conn, OWNER, member)

    queued = [row[0] for row in conn.execute("SELECT photo_id FROM photo_removals")]
    assert queued == [member]
    with pytest.raises(PhotoRemovalRefused):
        request_photo_removal(conn, OWNER, main)


def test_a_photo_in_no_group_cannot_be_removed(conn):
    alone = _photo(conn, "e1")
    regroup_duplicates(conn, OWNER, RULE)

    with pytest.raises(PhotoRemovalRefused):
        request_group_removal(conn, OWNER, alone)
    with pytest.raises(PhotoRemovalRefused):
        request_photo_removal(conn, OWNER, alone)


def test_a_worker_pass_groups_every_account_on_its_own(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_context(settings)
    other = OWNER + 1
    main = _photo(ctx.conn, "f1", pixels=4000, thumb_key="t1")
    member = _photo(ctx.conn, "f2", thumb_key="t2")
    their_main = _photo(ctx.conn, "f3", owner_id=other, pixels=4000, thumb_key="t3")
    their_member = _photo(ctx.conn, "f4", owner_id=other, thumb_key="t4")

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    assert duplicate_group(ctx.conn, OWNER, member) == [main, member]
    assert duplicate_group(ctx.conn, other, their_member) == [their_main, their_member]
