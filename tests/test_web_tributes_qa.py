"""TECH-67: the Tributes page — its grid (AC1), the person picker (AC2), the create job
with progress and Cancel (AC3, AC4, AC7) and tribute navigation (AC9) — design §11, §13."""

import html
import re
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from tests.factories import add_photo
from tests.i18n_qa.support import main, visible_text
from tests.test_tribute_qa import (
    ANNA,
    BEN,
    CAKE_RU,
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

CARA = "Cara"
TRIBUTES_URL = "/organize?by=tributes"
CREATE_URL = "/organize/tributes"
PROGRESS_URL = "/organize/tributes/progress"
CANCEL_URL = "/organize/tributes/cancel"
REVIEW_URL = "/organize/tributes/new"
BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
WAIT_SECONDS = 10.0


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
        model = test_client.app.state.inference_override
        if isinstance(model, TributeModel):
            model.release.set()
        test_client.app.state.await_tribute()
        test_client.app.state.await_build()


def _conn(client):
    return client.app.state.context.conn


def _page(client, url: str = TRIBUTES_URL) -> str:
    response = client.get(url)
    assert response.status_code == 200
    return response.text


def _text(body: str) -> str:
    return html.unescape(visible_text(main(body)))


def _create(client, person_id: int):
    return client.post(CREATE_URL, data={"person_id": str(person_id)}, follow_redirects=False)


def _wait_for(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def _tribute_people(client) -> list[int]:
    return sorted(params["person_id"] for params in stored_tributes(_conn(client)).values())


def _lists(text: str, name: str, count: int) -> bool:
    return re.search(rf"{name}\D{{0,40}}\b{count}\b|\b{count}\b\D{{0,40}}{name}", text) is not None


@pytest.fixture
def grid(client):
    """A memory of 2 photos and Anna's tribute of 3: the tribute is `memory-0`, the memory
    `memory-1` — one shared key order (D3)."""
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    for photo_id in (4, 5):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the sea",
                  shot_at=f"2025-07-12T1{photo_id}:00:00")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [4, 5], SIGNATURE)])
    store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[1, 2, 3],
                  person_id=anna, person_name=ANNA)
    return anna


# --- AC1: the Tributes grid -------------------------------------------------------------


def test_the_tributes_page_shows_every_tribute_and_no_memory(client, grid):
    ben = add_person_photos(_conn(client), BEN, {6: 3, 7: 4})
    store_tribute(_conn(client), title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[6, 7],
                  person_id=ben, person_name=BEN)

    body = _page(client)

    assert re.search(r'<option value="tributes"\s+selected', body)
    assert CAKE_TITLE in body and LEGEND_TITLE in body
    assert BEACH not in body


def test_the_memories_page_no_longer_shows_tributes(client, grid):
    body = _page(client, "/organize?by=memories")

    assert BEACH in body
    assert CAKE_TITLE not in body
    assert 'href="/feed/memory-1?lang=en"' in body


# --- AC2: the person picker -------------------------------------------------------------


def test_the_picker_lists_people_with_two_captioned_photos_and_their_count(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3}, uncaptioned=(4,))
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    add_person_photos(conn, CARA, {21: 0, 22: 1}, uncaptioned=(22,))

    body = _page(client)

    assert f'action="{REVIEW_URL}"' in body
    assert 'name="person_id"' in body and f'value="{anna}"' in body
    text = _text(body)
    assert _lists(text, ANNA, 3)
    assert _lists(text, BEN, 2)
    assert CARA not in text


def test_the_picker_offers_a_person_who_has_a_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3, 5: 4})
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    text = _text(_page(client))

    assert _lists(text, BEN, 2)
    assert _lists(text, ANNA, 5)


def test_with_nobody_to_offer_the_page_points_to_naming_faces(client):
    add_person_photos(_conn(client), CARA, {21: 0, 22: 1}, uncaptioned=(22,))

    body = _page(client)

    assert 'href="/people"' in main(body)
    assert 'name="person_id"' not in body


# --- AC3: create in the background, progress, Cancel ------------------------------------


def test_create_returns_at_once_shows_progress_and_then_the_tribute(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])},
                         russian={CAKE_TITLE: CAKE_RU}, hold_for=ANNA)
    client.app.state.inference_override = model

    response = _create(client, anna)

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"
    job = client.app.state.tribute_job
    assert job is not None and job.person_id == anna
    assert job.stage
    progress = html.unescape(_page(client, PROGRESS_URL))
    assert job.stage in progress
    assert re.search(r"\b\d{1,3}\s?%", progress)
    assert CANCEL_URL in progress + _page(client)

    model.release.set()

    assert _wait_for(lambda: _tribute_people(client) == [anna])
    client.app.state.await_tribute()
    assert CAKE_TITLE in _page(client)


def test_cancel_stops_the_job_and_stores_nothing(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])},
                         russian={CAKE_TITLE: CAKE_RU}, hold_for=ANNA)
    client.app.state.inference_override = model
    assert _create(client, anna).status_code == 303
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"

    client.post(CANCEL_URL, follow_redirects=False)
    model.release.set()

    assert _wait_for(lambda: client.app.state.tribute_job is None)
    client.app.state.await_tribute()
    assert model.text_prompts == []
    assert _tribute_people(client) == []
    assert CAKE_TITLE not in _page(client)


# --- AC4: a second Create cancels the running job and starts the new one ----------------


def test_a_second_create_cancels_the_running_job_and_makes_the_new_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    ben = add_person_photos(conn, BEN, {11: 0, 12: 1, 13: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3]),
                          BEN: answer(LEGEND_TITLE, LEGEND_TEXT, [11, 12, 13])},
                         hold_for=ANNA)
    client.app.state.inference_override = model
    assert _create(client, anna).status_code == 303
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"
    first = client.app.state.tribute_job

    second = _create(client, ben)

    assert second.status_code == 303
    assert second.headers["location"] == TRIBUTES_URL
    assert first.cancel.is_set()
    model.release.set()
    assert _wait_for(lambda: _tribute_people(client) == [ben]
                     and client.app.state.tribute_job is None)
    client.app.state.await_tribute()
    assert _tribute_people(client) == [ben]


# --- AC7: no usable tribute: nothing stored, the page says so ---------------------------


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("500 Internal Server Error"), id="model-error"),
        pytest.param(answer(CAKE_TITLE, "", [1, 2, 3]), id="no-description"),
    ],
)
def test_a_tribute_that_cannot_be_written_stores_nothing_and_says_so(client, reply):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    named_before = _text(_page(client)).count(ANNA)
    client.app.state.inference_override = TributeModel({ANNA: reply})

    assert _create(client, anna).status_code == 303
    assert _wait_for(lambda: client.app.state.tribute_job is None)
    client.app.state.await_tribute()

    assert _tribute_people(client) == []
    assert _text(_page(client)).count(ANNA) > named_before


# --- AC9: a tribute card works like a memory card, and returns to Tributes --------------


def test_a_tribute_card_has_its_films_and_retell(client, grid):
    body = _page(client)

    assert 'id="films-memory-0"' in body
    assert 'href="/feed/memory-0?lang=en"' in body
    assert 'href="/feed/memory-0?lang=ru"' in body
    assert 'action="/feed/memory-0/rebuild"' in body


def test_closing_a_tribute_film_returns_to_the_tributes_page(client, grid):
    tribute_film = _page(client, "/feed/memory-0")
    memory_film = _page(client, "/feed/memory-1")

    assert f'data-origin="{TRIBUTES_URL}"' in tribute_film
    assert 'data-origin="/organize?by=memories"' in memory_film


def test_a_tribute_card_polls_the_tributes_page_while_its_film_is_made(client, grid):
    client.app.state.feed_building = ("memory-0", "en")
    try:
        body = _page(client)
    finally:
        client.app.state.feed_building = None

    assert f'hx-get="{TRIBUTES_URL}"' in body
    assert 'hx-get="/organize?by=memories"' not in body


def test_retelling_a_tribute_returns_to_the_tributes_page(client, grid):
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [3, 2, 1])})

    response = client.post("/feed/memory-0/rebuild", follow_redirects=False)
    client.app.state.await_build()

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL


def test_a_photo_opened_from_a_tribute_pages_within_it_and_closes_to_tributes(client, grid):
    body = _page(client, "/photo/2?ctx=album:tributes::memory-0")

    assert CAKE_TITLE in body
    assert "2 / 3" in body
    assert 'href="/photo/3?ctx=album%3Atributes%3A%3Amemory-0"' in body
    assert f'class="photo-close" href="{TRIBUTES_URL}"' in body
