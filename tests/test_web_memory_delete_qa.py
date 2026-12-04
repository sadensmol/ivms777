"""TECH-75: the Delete control on memory and tribute cards (AC1, AC2, AC9), the delete route
by stored id (AC3-AC8) and the films that run or wait during a delete (AC10) — design §11,
§13."""

import html
import re
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from chat.agent import find_memories
from tests.factories import add_photo
from tests.i18n_qa.support import visible_text
from tests.test_tribute_qa import (
    ANNA,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    OWNER,
    SIGNATURE,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
    stored_tributes,
)
from web.app import create_app

MEMORIES_URL = "/organize?by=memories"
TRIBUTES_URL = "/organize?by=tributes"
CREATE_TRIBUTE_URL = "/organize/tributes"
BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
WOODS = "Woods walk"
WOODS_TEXT = "Rain all day in the woods."
WAIT_SECONDS = 10.0
HTMX = {"HX-Request": "true"}
# The grid keys are positions in one list of memories and tributes, size first:
# Anna's tribute (4 photos) is memory-0, Woods (3) memory-1, Beach (2) memory-2.
TRIBUTE_KEY, WOODS_KEY, BEACH_KEY = "memory-0", "memory-1", "memory-2"
BEACH_KEY_AFTER_WOODS = "memory-1"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client
        model = test_client.app.state.inference_override
        if isinstance(model, TributeModel):
            model.release.set()
        test_client.app.state.await_tribute()
        test_client.app.state.await_build()


def _conn(client):
    return client.app.state.context.conn


@pytest.fixture
def grid(client) -> dict[str, int]:
    """Anna's tribute and two memories; title -> stored group id."""
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    for photo_id in (11, 12, 13, 14, 15):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the sea",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE),
                                   Memory(WOODS, WOODS_TEXT, [13, 14, 15], SIGNATURE)])
    store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[1, 2, 3, 4],
                  person_id=anna, person_name=ANNA)
    return {row["name"]: int(row["id"]) for row in conn.execute(
        "SELECT id, name FROM groups WHERE kind = 'memory'")}


def _page(client, url: str) -> str:
    response = client.get(url)
    assert response.status_code == 200
    return response.text


def _delete_url(group_id: int) -> str:
    return f"/organize/memories/{group_id}/delete"


def _delete(client, group_id: int, headers: dict[str, str] | None = None):
    return client.post(_delete_url(group_id), headers=headers, follow_redirects=False)


def _card(body: str, title: str) -> str:
    """The `<section class="album">` card that shows `title`."""
    for card in re.findall(r'<section class="album">.*?</section>', body, re.DOTALL):
        if f"<h2>{html.escape(title)}</h2>" in card:
            return card
    raise AssertionError(f"no card shows {title!r}")


def _delete_form(card: str) -> str:
    """The card's delete form: a post form whose action ends in /delete under memories."""
    for form in re.findall(r"<form\b.*?</form>", card, re.DOTALL):
        if re.search(r'action="/organize/memories/\d+/delete"', form):
            return form
    raise AssertionError("the card has no delete form")


def _delete_action(card: str) -> str:
    found = re.search(r'action="(/organize/memories/\d+/delete)"', _delete_form(card))
    assert found is not None
    return found.group(1)


def _titles(client) -> set[str]:
    return {row["name"] for row in _conn(client).execute(
        "SELECT name FROM groups WHERE kind = 'memory'")}


def _wait_for(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


# --- AC1: every memory card and every tribute card has Delete ---------------------------


def test_every_memory_card_has_a_delete_form_for_its_own_memory(client, grid):
    body = _page(client, MEMORIES_URL)

    for title in (BEACH, WOODS):
        form = _delete_form(_card(body, title))
        assert f'action="{_delete_url(grid[title])}"' in form
        assert re.search(r'method="post"', form, re.IGNORECASE)
        assert "Delete" in visible_text(form)


def test_every_tribute_card_has_a_delete_form_for_its_own_tribute(client, grid):
    body = _page(client, TRIBUTES_URL)

    form = _delete_form(_card(body, CAKE_TITLE))
    assert f'action="{_delete_url(grid[CAKE_TITLE])}"' in form
    assert "Delete" in visible_text(form)


# --- AC2: the confirmation names what goes and what stays -------------------------------


def test_the_delete_asks_first_and_says_films_notes_narration_go_and_photos_stay(client, grid):
    form = _delete_form(_card(_page(client, MEMORIES_URL), WOODS))

    found = re.search(r'hx-confirm="([^"]+)"', form)
    assert found is not None, "the delete asks no confirmation"
    question = html.unescape(found.group(1)).casefold()
    for word in ("film", "note", "narration", "photo"):
        assert word in question, word


# --- AC3: a confirmed delete removes the memory -----------------------------------------


def test_a_deleted_memory_is_gone_from_its_grid_and_chat_search_and_its_photos_stay(
        client, grid):
    response = _delete(client, grid[WOODS])

    assert response.status_code == 303
    body = _page(client, MEMORIES_URL)
    assert WOODS not in body and BEACH in body
    assert find_memories(_conn(client), OWNER, "rain") == []
    assert _conn(client).execute(
        "SELECT count(*) AS n FROM photos WHERE id IN (13, 14, 15)").fetchone()["n"] == 3


# --- AC4: the other cards stay, and each film link opens its own memory -----------------


def test_after_a_delete_each_remaining_film_link_opens_its_own_memory(client, grid):
    assert _delete(client, grid[WOODS]).status_code == 303

    for url, title in ((MEMORIES_URL, BEACH), (TRIBUTES_URL, CAKE_TITLE)):
        card = _card(_page(client, url), title)
        found = re.search(r'href="(/feed/memory-\d+)\?lang=en"', card)
        assert found is not None, title
        assert title in _page(client, found.group(1))
    assert _titles(client) == {BEACH, CAKE_TITLE}


# --- AC5: a stale page deletes the memory its card showed -------------------------------


def test_a_stale_page_deletes_the_memory_its_card_showed_after_the_keys_shift(client, grid):
    stale = _page(client, MEMORIES_URL)
    woods_action = _delete_action(_card(stale, WOODS))
    beach_action = _delete_action(_card(stale, BEACH))
    assert client.post(woods_action, follow_redirects=False).status_code == 303

    response = client.post(beach_action, follow_redirects=False)

    assert response.status_code == 303
    assert _titles(client) == {CAKE_TITLE}


def test_a_stale_page_deletes_its_memory_after_the_first_card_went(client, grid):
    tribute_action = _delete_action(_card(_page(client, TRIBUTES_URL), CAKE_TITLE))
    woods_action = _delete_action(_card(_page(client, MEMORIES_URL), WOODS))
    assert client.post(tribute_action, follow_redirects=False).status_code == 303

    response = client.post(woods_action, follow_redirects=False)

    assert response.status_code == 303
    assert _titles(client) == {BEACH}


# --- AC6: a deleted tribute frees its person -------------------------------------------


def test_after_a_tribute_is_deleted_its_person_is_in_the_picker_again(client, grid):
    anna = stored_tributes(_conn(client))[grid[CAKE_TITLE]]["person_id"]

    assert _delete(client, grid[CAKE_TITLE]).status_code == 303

    body = _page(client, TRIBUTES_URL)
    picker = re.search(r'<select\b[^>]*name="person_id".*?</select>', body, re.DOTALL)
    assert picker is not None, "the picker offers nobody"
    assert f'value="{anna}"' in picker.group(0)


def test_after_a_tribute_is_deleted_create_writes_a_new_tribute_for_that_person(client, grid):
    old_id = grid[CAKE_TITLE]
    anna = stored_tributes(_conn(client))[old_id]["person_id"]
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [4, 3, 2, 1])})
    assert _delete(client, old_id).status_code == 303

    response = client.post(CREATE_TRIBUTE_URL, data={"person_id": str(anna)},
                           follow_redirects=False)

    assert response.status_code == 303
    assert _wait_for(lambda: [params["person_id"] for params in
                              stored_tributes(_conn(client)).values()] == [anna]
                     and client.app.state.tribute_job is None)
    client.app.state.await_tribute()
    assert LEGEND_TITLE in _page(client, TRIBUTES_URL)
    assert old_id not in stored_tributes(_conn(client))


# --- AC7: back on the grid the delete came from -----------------------------------------


def test_a_memory_delete_returns_to_the_memories_grid(client, grid):
    response = _delete(client, grid[WOODS])

    assert response.status_code == 303
    assert response.headers["location"] == MEMORIES_URL


def test_a_tribute_delete_returns_to_the_tributes_grid(client, grid):
    response = _delete(client, grid[CAKE_TITLE])

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL


def test_an_htmx_delete_reloads_the_page_in_place(client, grid):
    response = _delete(client, grid[WOODS], headers=HTMX)

    assert response.status_code == 200
    assert response.headers.get("HX-Refresh") == "true"
    assert WOODS not in _titles(client)


# --- AC8: an id that is no longer a memory ----------------------------------------------


def test_deleting_an_already_deleted_tribute_answers_404_and_changes_nothing(client, grid):
    assert _delete(client, grid[CAKE_TITLE]).status_code == 303

    response = _delete(client, grid[CAKE_TITLE])

    assert response.status_code == 404
    assert _titles(client) == {BEACH, WOODS}


# --- AC9: no delete while a rebuild or a retelling runs ---------------------------------


def test_the_delete_control_is_disabled_while_memories_are_rebuilt_or_retold(client, grid):
    client.app.state.memories_building = True

    form = _delete_form(_card(_page(client, MEMORIES_URL), WOODS))

    assert re.search(r"<button\b[^>]*\bdisabled\b", form)


def test_a_delete_while_memories_are_rebuilt_deletes_nothing_and_returns_to_the_grid(
        client, grid):
    client.app.state.memories_building = True

    response = _delete(client, grid[WOODS])

    assert response.status_code == 303
    assert response.headers["location"] == MEMORIES_URL
    assert _titles(client) == {BEACH, WOODS, CAKE_TITLE}


def test_a_tribute_delete_while_a_retelling_runs_deletes_nothing_and_returns_to_tributes(
        client, grid):
    client.app.state.memories_building = True

    response = _delete(client, grid[CAKE_TITLE])

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL
    assert _titles(client) == {BEACH, WOODS, CAKE_TITLE}


# --- AC10: films that run or wait during a delete ---------------------------------------


def test_deleting_a_memory_whose_film_is_made_stops_that_film(client, grid):
    state = client.app.state
    state.feed_run = 5
    state.feed_building = (WOODS_KEY, "en")
    state.feed_progress = {"stage": "composing the music", "fraction": 0.4}

    assert _delete(client, grid[WOODS]).status_code == 303

    assert state.feed_run > 5
    assert state.feed_building is None
    assert state.feed_progress == {}


def test_deleting_a_memory_whose_film_waits_drops_that_film(client, grid):
    state = client.app.state
    state.feed_run = 5
    state.feed_building = (TRIBUTE_KEY, "en")
    state.feed_queued = (WOODS_KEY, "ru")

    assert _delete(client, grid[WOODS]).status_code == 303

    assert state.feed_queued is None
    assert state.feed_building == (TRIBUTE_KEY, "en")
    assert state.feed_run == 5


def test_a_waiting_film_of_another_memory_still_waits_for_that_memory(client, grid):
    state = client.app.state
    state.feed_run = 5
    state.feed_building = (WOODS_KEY, "en")
    state.feed_queued = (BEACH_KEY, "en")

    assert _delete(client, grid[WOODS]).status_code == 303

    assert state.feed_queued == (BEACH_KEY_AFTER_WOODS, "en")
    assert BEACH in _page(client, f"/feed/{state.feed_queued[0]}")


def test_a_film_of_another_memory_being_made_goes_on_for_that_memory(client, grid):
    state = client.app.state
    state.feed_run = 5
    state.feed_building = (BEACH_KEY, "en")
    state.feed_progress = {"stage": "composing the music", "fraction": 0.4}

    assert _delete(client, grid[WOODS]).status_code == 303

    assert state.feed_run == 5
    assert state.feed_building == (BEACH_KEY_AFTER_WOODS, "en")
    assert state.feed_progress == {"stage": "composing the music", "fraction": 0.4}
