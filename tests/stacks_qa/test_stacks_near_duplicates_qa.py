"""Regression tests (TECH-64 PR round 2d): near-duplicate stacks together with main's
near-duplicate groups (design §6.1, §6.3, §13): a hidden group member is never stacked,
"Remove from library" drops a stack it leaves with one photo, and a tile shows both badges."""

import re

import pytest
from fastapi.testclient import TestClient

from ingest.folders import process_photo_removals, request_photo_removal
from ingest.stacks import StackParams, list_stacks, run_stacking
from storage.local import LocalStorage
from tests.stacks_qa.support import (
    OWNER,
    add_indexed_photo,
    grid_tiles,
    seed_stack,
    shot,
    stack_id_of,
    stack_sets,
    tile_photo_id,
    unit_vector,
)
from web.app import create_app

PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)
GRID = "/library/page?offset=0"
HIDDEN_MEMBER = 9


def _hide(conn, member_id: int, main_id: int) -> None:
    conn.execute("UPDATE photos SET duplicate_of = ? WHERE id = ?", (main_id, member_id))


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_a_hidden_near_duplicate_member_is_never_stacked(conn):
    for photo_id in (1, 2, 3):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
    _hide(conn, 2, 1)

    run_stacking(conn, OWNER, PARAMS)

    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 3})}


def test_removing_a_photo_from_the_library_drops_a_stack_it_leaves_with_one_photo(
        conn, tmp_path):
    for photo_id in (1, 2, 3, 4, 5):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
    _hide(conn, 2, 1)
    seed_stack(conn, cover_id=3, photo_ids=(1, 3))
    kept = seed_stack(conn, cover_id=4, photo_ids=(4, 5))

    request_photo_removal(conn, OWNER, 1)
    process_photo_removals(conn, LocalStorage(tmp_path / "orig"),
                           LocalStorage(tmp_path / "thumbs"), OWNER, 320, 1600)

    assert [row["id"] for row in conn.execute("SELECT id FROM stacks")] == [kept]


def test_a_stack_cover_with_hidden_near_duplicates_shows_both_badges(client):
    conn = client.app.state.context.conn
    for photo_id in (1, 2, 3, HIDDEN_MEMBER):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
    _hide(conn, HIDDEN_MEMBER, 1)
    stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))

    html = client.get(GRID).text

    tiles = grid_tiles(html)
    assert [tile_photo_id(tile) for tile in tiles] == [1]
    assert stack_id_of(tiles[0]["href"]) == stack_id
    assert tiles[0]["stack_badge"] is not None and tiles[0]["stack_badge"].split() == ["⧉", "3"]
    near = re.findall(r'class="tile-badge tile-badge-near"[^>]*>([^<]*)<', html)
    assert [text.split() for text in near] == [["⧉", "1"]]
