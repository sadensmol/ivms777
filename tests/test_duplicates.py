"""Near-duplicates (design §6.1): the hash, the group lookup, the regroup signature and
the removal requests."""

import io
import json
import math
import re
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from albums.memories_build import rebuild_memory
from albums.memory_store import Memory, read_memories, replace_memories
from albums.seeds import seed_candidates
from albums.tribute import tribute_candidates, tribute_photos
from config import Settings
from db.connection import SCHEMA_VERSION, connect, migrate
from embedding.base import EMBED_DIM
from embedding.store import write_vector
from feed.signals import read_signals
from inference.fakes import FakeInferenceClient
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
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab
from storage.keys import content_key
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.pages import Page, visible_text
from web.app import VOCAB_PATH, create_app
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


OTHER_OWNER = 2
GRID_PX = 320
DETAIL_PX = 1600
HEX16 = re.compile(r"[0-9a-f]{16}")


def require_duplicate_schema(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
    assert "duplicate_of" in columns, "photos has no duplicate_of column"
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'photo_removals'"
    ).fetchone()
    assert table is not None, "the schema has no photo_removals outbox"


def duplicate_of(conn: sqlite3.Connection, photo_id: int) -> int | None:
    require_duplicate_schema(conn)
    row = conn.execute("SELECT duplicate_of FROM photos WHERE id = ?", (photo_id,)).fetchone()
    assert row is not None, f"photo {photo_id} is gone"
    return row["duplicate_of"]


def link(conn: sqlite3.Connection, member_id: int, main_id: int) -> None:
    require_duplicate_schema(conn)
    conn.execute("UPDATE photos SET duplicate_of = ? WHERE id = ?", (main_id, member_id))


def removal_requested(conn: sqlite3.Connection, photo_id: int) -> bool:
    require_duplicate_schema(conn)
    return conn.execute(
        "SELECT 1 FROM photo_removals WHERE photo_id = ?", (photo_id,)
    ).fetchone() is not None


def library_photo(
    conn: sqlite3.Connection,
    tag: str,
    *,
    owner_id: int = OWNER,
    pixels: tuple[int, int] = (4000, 3000),
    size_bytes: int = 1_000_000,
    phash: str | None = None,
    **columns: object,
) -> int:
    """A photo that is in the library grid (it has a thumbnail key)."""
    content_hash = f"{tag:0>64}"[-64:]
    return add_photo(
        conn, owner_id=owner_id, content_hash=content_hash,
        thumb_key=thumb_key(content_hash, GRID_PX),
        width=pixels[0], height=pixels[1], bytes=size_bytes, phash=phash, **columns,
    )


def content_hash_of(conn: sqlite3.Connection, photo_id: int) -> str:
    return conn.execute(
        "SELECT content_hash FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["content_hash"]


def scene(seed: int, width: int = 480, height: int = 360) -> np.ndarray:
    """A smooth, asymmetric picture of coloured blobs: its mirror has the same colours
    and a different layout."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(float)
    image = (x / width)[..., None] * np.array([60.0, 30.0, 10.0])
    for _ in range(6):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        radius = rng.uniform(30, 120)
        colour = rng.uniform(0, 255, 3)
        blob = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius * radius)))
        image = image + blob[..., None] * colour
    return np.clip(image, 0, 255).astype(np.uint8)


def burst_frame(picture: np.ndarray) -> np.ndarray:
    """The next frame of a burst: moved 3 px and a little brighter."""
    return np.clip(np.roll(picture, 3, axis=1).astype(int) + 8, 0, 255).astype(np.uint8)


def jpeg(picture: np.ndarray, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def store_thumbnails(app_context, photo_id: int, data: bytes) -> None:
    content_hash = content_hash_of(app_context.conn, photo_id)
    for px in (GRID_PX, DETAIL_PX):
        app_context.derived.write(thumb_key(content_hash, px), data)


def store_original(app_context, photo_id: int, data: bytes) -> str:
    key = content_key(content_hash_of(app_context.conn, photo_id), ".jpg")
    app_context.originals.write(key, data)
    return key


def unit_vector(index: int) -> list[float]:
    vector = [0.0] * EMBED_DIM
    vector[index] = 1.0
    return vector


def embed_pair(conn: sqlite3.Connection, first: int, second: int, cosine: float) -> None:
    """Give two photos image vectors whose cosine is exactly `cosine`."""
    other = math.sqrt(1.0 - cosine * cosine)
    write_vector(conn, first, unit_vector(0))
    tilted = [0.0] * EMBED_DIM
    tilted[0], tilted[1] = cosine, other
    write_vector(conn, second, tilted)
    conn.execute(
        "UPDATE photos SET embedding_model = 'fake' WHERE id IN (?, ?)", (first, second)
    )


def models_down(monkeypatch) -> None:
    """Every model client fails to build, so only model-free work can run."""
    def unavailable(self, *args, **kwargs):
        raise RuntimeError("the models service is unavailable in this test")

    for name in ("build_embedder", "build_models_client", "build_inference_client"):
        monkeypatch.setattr(Settings, name, unavailable)


def bits(count: int, *, high: bool = False) -> str:
    """A 16-hex pHash with `count` set bits, from the low end (or the high end)."""
    value = (1 << count) - 1
    if high:
        value <<= 64 - count
    return f"{value:016x}"


@pytest.fixture
def ctx(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return build_context(settings)


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


SEED = 2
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


PHOTOS = 700
SCENES = 45
PHASH_MAX = 10
IMAGE_MIN = 0.90
BLOCK = 256
SIZES = ((4000, 3000), (3000, 2000), (2000, 1500))
BYTES = (1_000, 2_000)
BLOCKS_SEED = 73


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _expected_mains(photos: list[dict]) -> dict[int, int | None]:
    """The near-duplicate rule, walked one photo at a time."""
    ordered = sorted(photos, key=lambda p: (-p["pixels"], -p["bytes"], p["id"]))
    mains: list[dict] = []
    result: dict[int, int | None] = {}
    for photo in ordered:
        found = None
        for main in mains:
            if (photo["hash"] ^ main["hash"]).bit_count() > PHASH_MAX:
                continue
            first, second = photo["vector"], main["vector"]
            if first is not None and second is not None and float(first @ second) < IMAGE_MIN:
                continue
            found = main["id"]
            break
        result[photo["id"]] = found
        if found is None:
            mains.append(photo)
    return result


def test_a_large_library_groups_like_the_photo_by_photo_rule(ctx, monkeypatch):
    models_down(monkeypatch)
    rng = np.random.default_rng(BLOCKS_SEED)
    scene_hashes = [int(rng.integers(0, 2**63)) * 2 + int(rng.integers(0, 2)) for _ in range(SCENES)]
    scene_vectors = [_unit(rng.normal(size=EMBED_DIM)) for _ in range(SCENES)]
    photos: list[dict] = []
    for index in range(PHOTOS):
        scene = int(rng.integers(0, SCENES))
        value = scene_hashes[scene]
        for bit in rng.choice(64, size=int(rng.integers(0, 13)), replace=False):
            value ^= 1 << int(bit)
        width, height = SIZES[int(rng.integers(0, len(SIZES)))]
        size_bytes = BYTES[int(rng.integers(0, len(BYTES)))]
        photo_id = library_photo(
            ctx.conn, f"q{index}", phash=f"{value:016x}",
            pixels=(width, height), size_bytes=size_bytes,
        )
        vector = None
        if rng.random() < 0.5:
            raw = _unit(scene_vectors[scene] + rng.normal(scale=0.0098, size=EMBED_DIM))
            write_vector(ctx.conn, photo_id, raw.tolist())
            ctx.conn.execute("UPDATE photos SET embedding_model = 'fake' WHERE id = ?", (photo_id,))
            vector = _unit(np.asarray(raw, dtype=np.float32).astype(np.float64))
        photos.append({"id": photo_id, "hash": value, "pixels": width * height,
                       "bytes": size_bytes, "vector": vector})
    expected = _expected_mains(photos)
    position = {photo_id: rank for rank, photo_id in enumerate(
        p["id"] for p in sorted(photos, key=lambda p: (-p["pixels"], -p["bytes"], p["id"])))}
    crossing = [member for member, main in expected.items()
                if main is not None and position[member] // BLOCK != position[main] // BLOCK]
    refused_by_cosine = sum(
        1 for p in photos for q in photos
        if p["id"] < q["id"] and (p["hash"] ^ q["hash"]).bit_count() <= PHASH_MAX
        and p["vector"] is not None and q["vector"] is not None
        and float(p["vector"] @ q["vector"]) < IMAGE_MIN
    )
    assert crossing, "the data must hold groups that cross a block boundary"
    assert refused_by_cosine, "the data must hold hash-close pairs that the cosine refuses"

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    actual = {photo["id"]: duplicate_of(ctx.conn, photo["id"]) for photo in photos}
    assert actual == expected


LIBRARY_TILE = re.compile(r"/photo/(\d+)\?ctx=library")


def _tiles(body: str) -> dict[int, str]:
    return {int(found.group(1)): link.text for link in Page(body).find_all("a")
            if (found := LIBRARY_TILE.match(link.attrs.get("href", "")))}


def _group_of_three(conn, **columns) -> tuple[int, int, int, int]:
    main = library_photo(conn, "a1", shot_at="2030-03-01T10:00:00", **columns)
    first = library_photo(conn, "a2", shot_at="2030-03-01T10:00:01", **columns)
    second = library_photo(conn, "a3", shot_at="2030-03-01T10:00:02", **columns)
    alone = library_photo(conn, "a4", shot_at="2030-02-01T10:00:00", **columns)
    link(conn, first, main)
    link(conn, second, main)
    return main, first, second, alone


def test_the_grid_shows_the_main_photo_with_a_badge_and_hides_its_members(client):
    main, _, _, alone = _group_of_three(client.app.state.context.conn)

    tiles = _tiles(client.get("/library").text)

    assert set(tiles) == {main, alone}
    assert re.search(r"⧉\s*2\b", tiles[main]), tiles[main]
    assert "⧉" not in tiles[alone]


def test_a_search_hides_the_members_of_a_group(client):
    conn = client.app.state.context.conn
    main, first, second, alone = _group_of_three(conn, caption="beach")
    for photo_id in (main, first, second, alone):
        conn.execute(
            "INSERT INTO photo_fts(rowid, caption, tags_text) VALUES (?, 'beach', '')",
            (photo_id,),
        )

    tiles = _tiles(client.get("/library/page?offset=0&q=beach&planned=1").text)

    assert set(tiles) == {main, alone}


def test_prev_and_next_from_the_library_step_over_the_members(client):
    conn = client.app.state.context.conn
    older = library_photo(conn, "b1", shot_at="2031-01-01T00:00:00")
    member = library_photo(conn, "b2", shot_at="2031-06-01T00:00:00")
    main = library_photo(conn, "b3", shot_at="2031-12-01T00:00:00")
    link(conn, member, main)

    older_page = client.get(f"/photo/{older}?ctx=library").text
    main_page = client.get(f"/photo/{main}?ctx=library").text

    assert _nav_target(older_page, PREVIOUS).startswith(f"/photo/{main}?")
    assert _nav_target(main_page, NEXT).startswith(f"/photo/{older}?")




def _group(conn, tag: str = "c", *, owner_id: int = 1) -> tuple[int, int, int]:
    main = library_photo(conn, f"{tag}1", owner_id=owner_id, phash=ZERO, pixels=(4000, 3000))
    near = library_photo(conn, f"{tag}2", owner_id=owner_id, phash=bits(8), pixels=(3000, 2000))
    same = library_photo(conn, f"{tag}3", owner_id=owner_id, phash=ZERO, pixels=(2000, 1500))
    link(conn, near, main)
    link(conn, same, main)
    return main, near, same


BACK = "Back"
PREVIOUS = "Previous (←)"
NEXT = "Next (→)"


def _nav_target(body: str, title: str) -> str:
    found = Page(body).find_all("a", title=title)
    assert len(found) == 1, (title, found)
    return found[0].attrs["href"]


def _photo_exists(conn, photo_id: int) -> bool:
    return conn.execute("SELECT 1 FROM photos WHERE id = ?", (photo_id,)).fetchone() is not None


def test_a_member_page_lists_the_group_with_likeness_and_remove_buttons(client):
    main, near, same = _group(client.app.state.context.conn)

    page = Page(client.get(f"/photo/{near}").text)

    links = page.links()
    removes = {e.attrs["hx-post"] for e in page.find_all("button") if "hx-post" in e.attrs}
    for other in (main, same):
        assert any(re.fullmatch(rf"/photo/{other}\?ctx=duplicates(?::|%3A){near}", h)
                   for h in links), other
        assert f"/photo/{near}/duplicates/{other}/remove" in removes
    assert f"/photo/{near}/duplicates/remove-all" in removes
    assert re.search(r"\b8[78](?:[.,]5)?\s*%", page.text)


def test_a_duplicates_leaf_closes_to_its_origin_photo_and_pages_within_the_group(client):
    _, near, same = _group(client.app.state.context.conn)

    body = client.get(f"/photo/{same}?ctx=duplicates:{near}").text

    assert _nav_target(body, BACK) == f"/photo/{near}?ctx=library"
    assert re.fullmatch(rf"/photo/{near}\?ctx=duplicates(?::|%3A){near}", _nav_target(body, PREVIOUS))


def test_remove_records_a_request_and_shows_removing(client):
    conn = client.app.state.context.conn
    main, near, _ = _group(conn)

    response = client.post(f"/photo/{main}/duplicates/{near}/remove")

    assert response.status_code == 200
    assert "Removing" in visible_text(response.text)
    assert removal_requested(conn, near)
    assert _photo_exists(conn, near)


def test_remove_all_requests_every_member_and_keeps_the_main_photo(client):
    conn = client.app.state.context.conn
    main, near, same = _group(conn)

    response = client.post(f"/photo/{main}/duplicates/remove-all")

    assert response.status_code == 200
    assert removal_requested(conn, near)
    assert removal_requested(conn, same)
    assert not removal_requested(conn, main)


def test_remove_is_refused_for_a_photo_in_no_group(client):
    conn = client.app.state.context.conn
    alone = library_photo(conn, "d1", phash=ZERO)

    response = client.post(f"/photo/{alone}/duplicates/{alone}/remove")

    assert response.status_code == 409
    assert response.text.strip()
    assert not removal_requested(conn, alone)
    assert _photo_exists(conn, alone)


def test_remove_is_refused_for_a_photo_of_another_owner(client):
    conn = client.app.state.context.conn
    main, near, _ = _group(conn)
    their_main, their_near, _ = _group(conn, "e", owner_id=OTHER_OWNER)

    own = client.post(f"/photo/{main}/duplicates/{near}/remove")
    theirs = client.post(f"/photo/{their_main}/duplicates/{their_near}/remove")

    assert own.status_code == 200
    assert 400 <= theirs.status_code < 500
    assert not removal_requested(conn, their_near)


def test_remove_is_refused_when_no_photo_of_the_group_would_stay(client):
    conn = client.app.state.context.conn
    main = library_photo(conn, "f1", phash=ZERO, pixels=(4000, 3000))
    member = library_photo(conn, "f2", phash=ZERO, pixels=(3000, 2000))
    link(conn, member, main)

    first = client.post(f"/photo/{member}/duplicates/{main}/remove")
    last = client.post(f"/photo/{member}/duplicates/{member}/remove")

    assert first.status_code == 200
    assert removal_requested(conn, main)
    assert last.status_code == 409
    assert last.text.strip()
    assert not removal_requested(conn, member)


REQUESTED_AT = "2026-12-02T00:00:00"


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
        (OWNER, removed, REQUESTED_AT),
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


def test_remove_all_after_the_main_photo_was_queued_is_refused_with_no_write(client):
    conn = client.app.state.context.conn
    main = library_photo(conn, "r1", phash=bits(0), pixels=(4000, 3000))
    first = library_photo(conn, "r2", phash=bits(2), pixels=(3000, 2000))
    second = library_photo(conn, "r3", phash=bits(4), pixels=(2000, 1500))
    link(conn, first, main)
    link(conn, second, main)

    queued_main = client.post(f"/photo/{main}/duplicates/{main}/remove")
    remove_all = client.post(f"/photo/{main}/duplicates/remove-all")

    assert queued_main.status_code == 200
    assert remove_all.status_code == 409
    assert not removal_requested(conn, first)
    assert not removal_requested(conn, second)


def _keep(title: str) -> str:
    return json.dumps({"action": "answer", "keep": True, "title": title,
                       "description": f"{title}.", "drop_photo_ids": []})


def _day(conn, tag: str, hours: tuple[int, ...]) -> list[int]:
    return [library_photo(conn, f"{tag}{hour}", caption="a walk on the beach",
                          shot_at=f"2030-07-12T{hour:02d}:00:00") for hour in hours]


def _memory_id(conn, title: str) -> int:
    return conn.execute("SELECT id FROM groups WHERE name = ?", (title,)).fetchone()["id"]


def test_rebuild_memories_seeds_only_main_photos(conn):
    first, main, member, last = _day(conn, "a", (10, 11, 12, 13))
    link(conn, member, main)

    seeded = [photo_id for candidate in seed_candidates(conn, OWNER)
              for photo_id in candidate.photo_ids]

    assert sorted(seeded) == sorted([first, main, last])


def test_retell_tells_a_memory_without_its_near_duplicates(conn):
    first, main, member, last = _day(conn, "b", (10, 11, 12, 13))
    replace_memories(conn, OWNER, [Memory("Beach", "old", [first, main, member, last], "sig")])
    link(conn, member, main)

    memory = rebuild_memory(conn, FakeInferenceClient([_keep("Beach again")]), "planner",
                            OWNER, _memory_id(conn, "Beach"))

    assert memory is not None
    assert sorted(memory.photo_ids) == sorted([first, main, last])


def test_a_tribute_picks_and_counts_only_main_photos(conn):
    person = add_person(conn, name="Ann")
    faces = add_face_group(conn, person_id=person)
    main, member, other = _day(conn, "c", (10, 11, 15))
    for photo_id in (main, member, other):
        add_face(conn, photo_id=photo_id, group_id=faces, vector=(1.0, 0.0))
    link(conn, member, main)

    picked = tribute_photos(conn, OWNER, person)
    counted = {candidate.id: candidate.photos for candidate in tribute_candidates(conn, OWNER)}

    assert sorted(picked) == sorted([main, other])
    assert counted[person] == 2


def test_a_film_of_an_older_memory_skips_its_near_duplicates(conn):
    first, main, member = _day(conn, "d", (10, 11, 12))
    replace_memories(conn, OWNER, [Memory("Old", "built before", [first, main, member], "sig")])
    link(conn, member, main)

    shots = [signal.photo_id for signal in read_signals(conn, _memory_id(conn, "Old"))]

    assert sorted(shots) == sorted([first, main])


def test_a_film_skips_a_near_duplicate_whose_main_photo_is_not_in_the_memory(conn):
    first, member = _day(conn, "e", (10, 12))
    main = library_photo(conn, "e99", caption="a walk on the beach", shot_at="2030-08-01T10:00:00")
    replace_memories(conn, OWNER, [Memory("Partial", "built before", [first, member], "sig")])
    link(conn, member, main)

    shots = [signal.photo_id for signal in read_signals(conn, _memory_id(conn, "Partial"))]

    assert shots == [first]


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
CREATED_AT = "2026-01-01T00:00:00"


def test_migrating_a_library_from_before_near_duplicates_adds_the_schema_and_keeps_photos(
    tmp_path,
):
    conn = connect(tmp_path / "library.db")
    conn.execute(PHOTOS_BEFORE_TECH_73)
    conn.execute(
        "INSERT INTO photos(id, owner_id, content_hash, storage_key, created_at, updated_at)"
        " VALUES (7, 1, ?, 'ab/key.jpg', ?, ?)",
        (CONTENT_HASH, CREATED_AT, CREATED_AT),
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


PHASH = "0000000000000000"


@pytest.fixture
def embedded_pairs(conn: sqlite3.Connection) -> tuple[int, int, int, int]:
    ids = []
    for owner in (OWNER, OTHER_OWNER):
        for index, pixels in enumerate(((4000, 3000), (3000, 2000))):
            photo_id = library_photo(
                conn,
                f"replaced-vector-{owner}-{index}",
                owner_id=owner,
                pixels=pixels,
                phash=PHASH,
                embedding_model="fake",
            )
            write_vector(conn, photo_id, unit_vector(0))
            ids.append(photo_id)
    return ids[0], ids[1], ids[2], ids[3]


@pytest.mark.parametrize(
    ("initial_axis", "replacement_axis", "initially_joined", "finally_joined"),
    [
        pytest.param(1, 0, False, True, id="joining"),
        pytest.param(0, 1, True, False, id="separation"),
    ],
)
def test_replacing_an_existing_vector_recomputes_duplicate_membership(
    conn: sqlite3.Connection,
    embedded_pairs: tuple[int, int, int, int],
    initial_axis: int,
    replacement_axis: int,
    initially_joined: bool,
    finally_joined: bool,
) -> None:
    main, member, other_main, other_member = embedded_pairs
    write_vector(conn, member, unit_vector(initial_axis))
    assert regroup_duplicates(conn, OWNER, RULE)
    assert regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, member) == (main if initially_joined else None)
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OWNER, RULE)
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)

    write_vector(conn, member, unit_vector(replacement_axis))
    regroup_duplicates(conn, OWNER, RULE)

    assert duplicate_of(conn, member) == (main if finally_joined else None)
    assert duplicate_of(conn, main) is None
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert not regroup_duplicates(conn, OWNER, RULE)


def test_vector_replacement_preserves_the_other_owners_group_and_unchanged_fast_path(
    conn: sqlite3.Connection, embedded_pairs: tuple[int, int, int, int]
) -> None:
    main, member, other_main, other_member = embedded_pairs
    assert regroup_duplicates(conn, OWNER, RULE)
    assert regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, member) == main
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OWNER, RULE)
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)

    write_vector(conn, member, unit_vector(1))

    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, other_member) == other_main
    assert duplicate_of(conn, other_main) is None
