"""Regression tests (TECH-64 PR round 1): main's library person filter together with the
near-duplicate stack tiles, after the merge of main into the stacks branch (design §6.3,
§9, §13.1)."""

import html
import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from tests.factories import add_face, add_face_group, add_person
from tests.stacks_qa.support import (
    add_indexed_photo,
    grid_tiles,
    seed_stack,
    shot,
    stack_id_of,
    tile_photo_id,
    unit_vector,
)
from web.app import create_app

GRID = "/library/page?offset=0"
LATER_SECONDS = 3600
GONE_STACK_ID = 999
FACE_VECTOR = (1.0, 0.0, 0.0, 0.0)


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def library(client) -> dict[str, int]:
    """Photos 1–3 shot 5 s apart in one stack with cover 1, photo 4 an hour later on its own.
    Anna is in photos 2 and 4, not in the cover; Carl is in photo 4 only."""
    conn = client.app.state.context.conn
    for photo_id in (1, 2, 3):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * (photo_id - 1)))
    add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATER_SECONDS))
    stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))
    anna = add_person(conn, name="Anna")
    carl = add_person(conn, name="Carl")
    for person_id, photo_ids in ((anna, (2, 4)), (carl, (4,))):
        group_id = add_face_group(conn, person_id=person_id)
        for photo_id in photo_ids:
            add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)
    return {"stack": stack_id, "anna": anna, "carl": carl}


def _href(body: str, css_class: str) -> str | None:
    found = re.search(rf'class="{css_class}" href="([^"]*)"', body)
    return html.unescape(found.group(1)) if found else None


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def test_a_person_filter_shows_the_stack_once_by_its_matching_member_with_the_full_count(
        client, library):
    tiles = grid_tiles(client.get(f"{GRID}&person={library['anna']}").text)

    assert [tile_photo_id(tile) for tile in tiles] == [4, 2]
    stack_tile = tiles[1]
    assert stack_id_of(stack_tile["href"]) == library["stack"]
    assert stack_tile["stack_badge"] is not None and "3" in stack_tile["stack_badge"]
    assert _query(html.unescape(stack_tile["href"])).get("person") == [str(library["anna"])]


def test_a_person_filter_that_matches_no_stack_member_shows_no_stack_tile(client, library):
    tiles = grid_tiles(client.get(f"{GRID}&person={library['carl']}").text)

    assert [tile_photo_id(tile) for tile in tiles] == [4]
    assert stack_id_of(tiles[0]["href"]) is None


def test_a_stack_opened_under_a_person_filter_pages_the_whole_stack_and_closes_to_the_filter(
        client, library):
    anna = str(library["anna"])

    body = client.get(f"/photo/2?ctx=stack:{library['stack']}&person={anna}").text

    assert "2 / 3" in body
    previous, following = _href(body, "photo-nav prev"), _href(body, "photo-nav next")
    assert previous is not None and following is not None
    for url, photo_id in ((previous, 1), (following, 3)):
        assert urlsplit(url).path == f"/photo/{photo_id}"
        assert _query(url).get("ctx") == [f"stack:{library['stack']}"]
        assert _query(url).get("person") == [anna]
    close = _href(body, "photo-close")
    assert close == f"/library?person={anna}"


def test_a_gone_stack_link_under_a_person_filter_opens_the_person_filtered_library_leaf(
        client, library):
    anna = str(library["anna"])

    body = client.get(f"/photo/2?ctx=stack:{GONE_STACK_ID}&person={anna}").text

    assert "ctx=stack" not in body
    assert _href(body, "photo-nav next") is None
    previous = _href(body, "photo-nav prev")
    assert previous is not None
    assert urlsplit(previous).path == "/photo/4"
    assert _query(previous).get("person") == [anna]
    assert _href(body, "photo-close") == f"/library?person={anna}"
