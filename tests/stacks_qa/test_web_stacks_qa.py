"""AC2–AC5, AC7–AC11: the stack tile of the library, the stack on the photo page, the
review page with its owner actions, and the stacking job line."""

import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from ingest.stacks import get_stack
from tests.i18n_qa.support import has_cyrillic, main, store_language, visible_text
from tests.stacks_qa.support import (
    OTHER_OWNER,
    OWNER,
    add_indexed_photo,
    grid_tiles,
    seed_running_job,
    seed_stack,
    shot,
    stack_id_of,
    tile_photo_id,
    unit_vector,
)
from web.app import create_app

GRID = "/library/page?offset=0"
LATER_SECONDS = 3600
FILTER = "date_from=2025-01-01"
RUNNING_STAGE = "Comparing photos"
_LATIN_WORD = re.compile(r"\b[A-Za-z]{3,}\b")


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def conn(client):
    return client.app.state.context.conn


def _library(conn, cover_id: int = 1, *, cover_sources: tuple[str, ...] | None = None) -> int:
    """Photos 1–3 shot 5 s apart in one stack, photo 4 an hour later on its own.
    The library shows them newest first: 4, 3, 2, 1."""
    for photo_id in (1, 2, 3):
        add_indexed_photo(
            conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * (photo_id - 1)),
            sources=cover_sources if photo_id == cover_id else None,
        )
    add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATER_SECONDS))
    return seed_stack(conn, cover_id=cover_id, photo_ids=(1, 2, 3))


def _stack_tiles(html: str) -> list[dict]:
    return [tile for tile in grid_tiles(html) if stack_id_of(tile["href"]) is not None]


def _nav_target(body: str, direction: str) -> tuple[int, dict[str, list[str]]] | None:
    found = re.search(rf'class="photo-nav {direction}" href="([^"]+)"', body)
    if found is None:
        return None
    url = urlsplit(found.group(1).replace("&amp;", "&"))
    return int(url.path.rsplit("/", 1)[-1]), parse_qs(url.query)


def _collage(body: str) -> str:
    start = body.find('class="collection-collage"')
    assert start != -1, "the photo page shows no collage of the stack"
    return body[start:body.index("</div>", start)]


def _first_thumb_order(html: str, photo_ids: tuple[int, ...]) -> list[int]:
    positions = {photo_id: html.find(f'src="/thumb/{photo_id}"') for photo_id in photo_ids}
    missing = [photo_id for photo_id, position in positions.items() if position == -1]
    assert not missing, f"photos {missing} are not shown"
    return sorted(photo_ids, key=positions.__getitem__)


def test_the_library_shows_one_tile_per_stack_with_its_size(client, conn):
    stack_id = _library(conn)

    tiles = grid_tiles(client.get(GRID).text)

    assert [tile_photo_id(tile) for tile in tiles] == [4, 1]
    stack_tile = tiles[1]
    assert stack_id_of(stack_tile["href"]) == stack_id
    assert stack_tile["img"] == "/thumb/1"
    assert stack_tile["stack_badge"] is not None and "3" in stack_tile["stack_badge"]
    assert stack_id_of(tiles[0]["href"]) is None


def test_a_filter_that_hides_the_cover_shows_a_matching_member_with_the_full_count(
        client, conn):
    for photo_id in (1, 2, 3):
        sources = ("Pictures/2.jpg", "Desktop/2 copy.jpg") if photo_id == 2 else None
        add_indexed_photo(conn, photo_id, vector=unit_vector(0),
                          shot_at=shot(5 * (photo_id - 1)), sources=sources)
    stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))

    tiles = grid_tiles(client.get(f"{GRID}&dupes=1").text)

    assert [tile_photo_id(tile) for tile in tiles] == [2]
    assert stack_id_of(tiles[0]["href"]) == stack_id
    assert tiles[0]["stack_badge"] is not None and "3" in tiles[0]["stack_badge"]


def test_a_stack_tile_opens_the_whole_stack_and_closes_to_the_filtered_library(client, conn):
    stack_id = _library(conn, cover_id=2)

    body = client.get(f"/photo/2?ctx=stack:{stack_id}&{FILTER}").text

    collage = _collage(body)
    assert {int(pid) for pid in re.findall(r'src="/thumb/(\d+)"', collage)} == {1, 2, 3}
    assert "1 / 3" in body
    assert "photo-nav prev" not in body
    next_target = _nav_target(body, "next")
    assert next_target is not None
    assert next_target[0] == 1
    assert next_target[1].get("ctx") == [f"stack:{stack_id}"]
    assert 'class="photo-close" href="/library?date_from=2025-01-01"' in body


def test_the_last_photo_of_a_stack_pages_back_within_the_stack_only(client, conn):
    stack_id = _library(conn, cover_id=2)

    body = client.get(f"/photo/3?ctx=stack:{stack_id}").text

    assert "3 / 3" in body
    assert "photo-nav next" not in body
    prev_target = _nav_target(body, "prev")
    assert prev_target is not None
    assert prev_target[0] == 1
    assert prev_target[1].get("ctx") == [f"stack:{stack_id}"]


def test_the_review_page_lists_every_stack_of_the_owner_with_its_cover_first(client, conn):
    _library(conn, cover_id=2)
    for photo_id, seconds in ((5, 7200), (6, 7205)):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(seconds))
    seed_stack(conn, cover_id=6, photo_ids=(5, 6))
    for photo_id in (7, 8):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id),
                          owner_id=OTHER_OWNER)
    seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)

    response = client.get("/stacks")

    assert response.status_code == 200
    page = main(response.text)
    assert _first_thumb_order(page, (1, 2, 3)) == [2, 1, 3]
    assert _first_thumb_order(page, (5, 6)) == [6, 5]
    for photo_id in (4, 7, 8):
        assert f'src="/thumb/{photo_id}"' not in page


def test_make_cover_marks_the_photo_and_the_library_tile_shows_it(client, conn):
    stack_id = _library(conn, cover_id=1)

    response = client.post(f"/stacks/{stack_id}/cover", data={"photo_id": "3"})

    assert response.status_code == 200
    assert _first_thumb_order(response.text, (1, 2, 3))[0] == 3
    stack = get_stack(conn, OWNER, stack_id)
    assert stack is not None and (stack.cover_id, stack.cover_chosen) == (3, True)
    stack_tiles = _stack_tiles(client.get(GRID).text)
    assert [tile["img"] for tile in stack_tiles] == ["/thumb/3"]


def test_make_cover_of_a_photo_in_no_stack_is_refused(client, conn):
    stack_id = _library(conn)

    response = client.post(f"/stacks/{stack_id}/cover", data={"photo_id": "4"})

    assert response.status_code == 404


def test_make_cover_in_another_owners_stack_is_refused(client, conn):
    for photo_id in (7, 8):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id),
                          owner_id=OTHER_OWNER)
    other_stack = seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)

    response = client.post(f"/stacks/{other_stack}/cover", data={"photo_id": "8"})

    assert response.status_code == 404
    assert conn.execute(
        "SELECT cover_photo_id FROM stacks WHERE id = ?", (other_stack,)
    ).fetchone()["cover_photo_id"] == 7


def test_remove_from_stack_gives_the_photo_its_own_tile_again(client, conn):
    stack_id = _library(conn, cover_id=1)

    response = client.post(f"/stacks/{stack_id}/remove", data={"photo_id": "3"})

    assert response.status_code == 200
    tiles = grid_tiles(client.get(GRID).text)
    assert [tile_photo_id(tile) for tile in tiles] == [4, 3, 1]
    assert stack_id_of(tiles[1]["href"]) is None
    assert tiles[2]["stack_badge"] is not None and "2" in tiles[2]["stack_badge"]


def test_remove_of_a_photo_in_no_stack_is_refused(client, conn):
    stack_id = _library(conn)

    response = client.post(f"/stacks/{stack_id}/remove", data={"photo_id": "4"})

    assert response.status_code == 404


def test_an_exact_duplicate_that_covers_a_stack_shows_both_badges(client, conn):
    _library(conn, cover_id=1, cover_sources=("Pictures/1.jpg", "Desktop/1 copy.jpg"))

    stack_tiles = _stack_tiles(client.get(GRID).text)

    assert len(stack_tiles) == 1
    assert stack_tiles[0]["dupe_badge"] is not None and "×2" in stack_tiles[0]["dupe_badge"]
    assert stack_tiles[0]["stack_badge"] is not None and "3" in stack_tiles[0]["stack_badge"]
    assert conn.execute(
        "SELECT count(*) AS n FROM photos WHERE content_hash = 'qa-1-1'"
    ).fetchone()["n"] == 1


def test_the_job_line_shows_the_stage_the_percent_and_cancel(client, conn):
    seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

    body = client.get("/stacks/job").text

    assert RUNNING_STAGE in body
    assert "40%" in body
    assert "/stacks/cancel" in body


@pytest.mark.parametrize("page", ["/stacks", "/upload"])
def test_the_review_and_upload_pages_show_the_running_job(client, conn, page):
    seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

    body = client.get(page).text

    assert RUNNING_STAGE in body
    assert "40%" in body


def test_cancel_asks_the_running_job_to_stop(client, conn):
    seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

    response = client.post("/stacks/cancel")

    assert response.status_code == 200
    assert conn.execute(
        "SELECT cancel_requested_at FROM stack_runs WHERE owner_id = ?", (OWNER,)
    ).fetchone()["cancel_requested_at"] is not None


def test_the_review_page_in_russian_has_no_english_text(client, conn):
    _library(conn)
    seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)
    store_language(client, "ru")

    for text in (visible_text(main(client.get("/stacks").text)),
                 visible_text(client.get("/stacks/job").text)):
        assert has_cyrillic(text), text
        assert _LATIN_WORD.findall(text) == [], text


def test_the_stack_tile_and_the_stack_photo_page_in_russian(client, conn):
    stack_id = _library(conn)
    store_language(client, "ru")

    stack_tiles = _stack_tiles(client.get(GRID).text)
    body = client.get(f"/photo/1?ctx=stack:{stack_id}").text

    assert len(stack_tiles) == 1
    assert has_cyrillic(stack_tiles[0]["stack_title"] or "")
    _collage(body)
    collection = body[body.index('<div class="photo-collection"'):]
    collection = collection[:collection.index("</div>")]
    assert _LATIN_WORD.findall(visible_text(collection)) == [], collection


def test_a_stack_photo_opened_from_the_review_page_closes_to_it(client, conn):
    stack_id = _library(conn, cover_id=2)

    body = client.get(f"/photo/2?ctx=stack:{stack_id}&stack_origin=review").text

    assert 'class="photo-close" href="/stacks"' in body
    next_target = _nav_target(body, "next")
    assert next_target is not None
    assert next_target[1].get("stack_origin") == ["review"]


def test_an_old_stack_link_to_a_member_keeps_the_filtered_library_order(client, conn):
    stack_id = _library(conn, cover_id=1)

    body = client.get(f"/photo/3?ctx=stack:{stack_id + 1}&{FILTER}").text

    assert 'class="collection-collage"' not in body
    assert "2 / 2" in body
    prev_target = _nav_target(body, "prev")
    assert prev_target is not None
    assert prev_target[0] == 4
    assert 'class="photo-close" href="/library?date_from=2025-01-01"' in body


def test_a_stack_origin_other_than_review_is_never_a_close_target(client, conn):
    stack_id = _library(conn, cover_id=2)

    body = client.get(
        f"/photo/2?ctx=stack:{stack_id}&stack_origin=https://example.invalid/stacks"
    ).text

    assert 'class="photo-close" href="/library"' in body
    assert "example.invalid" not in body
    next_target = _nav_target(body, "next")
    assert next_target is not None
    assert "stack_origin" not in next_target[1]
