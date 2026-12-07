"""TECH-89: the tribute review flow on the web — the picker (AC1), the review page (AC2),
the suggestion job (AC3, AC4), the create checks (AC5), a tribute from the chosen photos
and the story (AC6), several tributes per person (AC8), the story as the film idea (AC9)
and the create with only a person (AC11) — design §11, §13."""

import html
import re
import time
from collections.abc import Callable
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import photo_ids_for_group
from albums.tribute import SUGGESTING
from config import Settings
from feed.ideas import read_idea
from tests.factories import add_person
from tests.i18n_qa.support import main, visible_text
from tests.test_tribute_qa import (
    ANNA,
    BEN,
    CAKE_RU,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
    stored_tributes,
)
from tests.test_tribute_review_qa import STORIES, STORY, StoryModel, listed_photos, stories
from web.app import create_app

TRIBUTES_URL = "/organize?by=tributes"
CREATE_URL = "/organize/tributes"
REVIEW_URL = "/organize/tributes/new"
SUGGEST_URL = "/organize/tributes/suggest"
SUGGEST_PROGRESS_URL = "/organize/tributes/suggest/progress"
SUGGEST_CANCEL_URL = "/organize/tributes/suggest/cancel"
NO_STORIES = "No story ideas could be written. Try again."
OTHER_STORIES = ("A quiet winter of puzzles.", "The great cookie mystery.", "Snow and sleds.")
FOREIGN_OWNER = 2
UNKNOWN_PERSON = 999
PASSWORD = "pass8chr"
WAIT_SECONDS = 10.0
# A story of exactly 1000 characters: 91 words of 10 letters and 90 single spaces.
STORY_WORD = "abcdefghij"
LONGEST_STORY = " ".join([STORY_WORD] * 91)
_PERCENT = re.compile(r"\b\d{1,3}\s?%")


def _release(app) -> None:
    model = app.state.inference_override
    if isinstance(model, TributeModel | StoryModel):
        model.release.set()


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
        _release(test_client.app)
        test_client.app.state.await_tribute_suggestions()
        test_client.app.state.await_tribute()
        test_client.app.state.await_build()


def _conn(client):
    return client.app.state.context.conn


def _page(client, url: str = TRIBUTES_URL) -> str:
    response = client.get(url)
    assert response.status_code == 200
    return response.text


def _text(body: str) -> str:
    return html.unescape(visible_text(body))


def _wait_for(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def _create(client, person_id: int, photo_ids: list[int] | None = None,
            prompt: str | None = None):
    data: dict[str, object] = {"person_id": str(person_id)}
    if photo_ids is not None:
        data["photo_ids"] = [str(photo_id) for photo_id in photo_ids]
    if prompt is not None:
        data["prompt"] = prompt
    response = client.post(CREATE_URL, data=data, follow_redirects=False)
    client.app.state.await_tribute()
    return response


def _suggest(client, person_id: int, photo_ids: list[int]):
    return client.post(SUGGEST_URL, data={"person_id": str(person_id),
                                          "photo_ids": [str(pid) for pid in photo_ids]})


def _anna_with_30_photos(conn) -> int:
    """Anna with 30 captioned photos, shot in id order (photo 1 is the oldest), one
    uncaptioned photo 31 and one near-duplicate member 32 of photo 1; Ben has 41 and 42."""
    anna = add_person_photos(conn, ANNA, {photo_id: photo_id for photo_id in range(1, 33)},
                             uncaptioned=(31,))
    conn.execute("UPDATE photos SET duplicate_of = 1 WHERE id = 32")
    add_person_photos(conn, BEN, {41: 3, 42: 4})
    return anna


def _even_24(ordered: list[int]) -> list[int]:
    """24 of `ordered`, spread evenly, the first and the last always in (design §11)."""
    last = len(ordered) - 1
    return [ordered[(index * last * 2 + 23) // 46] for index in range(24)]


class Checkboxes(HTMLParser):
    """Each `photo_ids` checkbox as (value, checked), in page order."""

    def __init__(self) -> None:
        super().__init__()
        self.boxes: list[tuple[int, bool]] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if (tag == "input" and attributes.get("type") == "checkbox"
                and attributes.get("name") == "photo_ids"):
            self.boxes.append((int(attributes.get("value") or 0), "checked" in attributes))


class StoryButtons(HTMLParser):
    """Each button with `data-prompt` as (type, data-prompt), in page order."""

    def __init__(self) -> None:
        super().__init__()
        self.buttons: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        attributes = {name: value or "" for name, value in attrs}
        if tag == "button" and "data-prompt" in attributes:
            self.buttons.append((attributes.get("type", ""), attributes["data-prompt"]))


def _checkboxes(body: str) -> list[tuple[int, bool]]:
    parsed = Checkboxes()
    parsed.feed(body)
    return parsed.boxes


def _story_buttons(body: str) -> list[tuple[str, str]]:
    parsed = StoryButtons()
    parsed.feed(body)
    return parsed.buttons


# --- AC1: the picker opens the review page ----------------------------------------------


def test_the_picker_opens_the_review_page_and_offers_a_person_with_a_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3, 5: 4})
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    body = _page(client)

    picker = re.search(rf'<form\b[^>]*\baction="{REVIEW_URL}"[^>]*>(.*?)</form>', body, re.DOTALL)
    assert picker is not None, "the picker is no form to the review page"
    assert re.search(r'\bmethod="get"', picker.group(0), re.IGNORECASE)
    assert 'name="person_id"' in picker.group(1)
    assert f'value="{anna}"' in picker.group(1)
    options = _text(picker.group(1))
    assert re.search(rf"{ANNA}\D{{0,40}}\b5\b", options)
    assert re.search(rf"{BEN}\D{{0,40}}\b2\b", options)


# --- AC2: the review page ---------------------------------------------------------------


def test_the_review_page_shows_every_usable_photo_with_the_default_24_checked(client):
    anna = _anna_with_30_photos(_conn(client))

    body = _page(client, f"{REVIEW_URL}?person_id={anna}")

    assert ANNA in _text(main(body))
    boxes = _checkboxes(body)
    every = list(range(1, 31))
    assert [value for value, _ in boxes] == every
    assert [value for value, checked in boxes if checked] == _even_24(every)
    assert f'href="{TRIBUTES_URL}"' in body


def test_with_24_photos_or_fewer_every_usable_photo_is_checked(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 3, 2: 2, 3: 1, 4: 0, 5: 4},
                             uncaptioned=(5,))

    boxes = _checkboxes(_page(client, f"{REVIEW_URL}?person_id={anna}"))

    assert boxes == [(4, True), (3, True), (2, True), (1, True)]


def _unknown_person(_conn) -> int:
    return UNKNOWN_PERSON


def _foreign_person(conn) -> int:
    return add_person(conn, owner_id=FOREIGN_OWNER, name=BEN)


@pytest.mark.parametrize("person", [pytest.param(_unknown_person, id="unknown"),
                                    pytest.param(_foreign_person, id="another-account")])
def test_the_review_page_of_an_unknown_or_foreign_person_is_404(client, person):
    add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})

    response = client.get(f"{REVIEW_URL}?person_id={person(_conn(client))}")

    assert response.status_code == 404


# --- AC3: the suggestion job ------------------------------------------------------------


def test_suggest_answers_at_once_with_stage_and_cancel_then_shows_three_story_buttons(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 7)})
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model

    response = _suggest(client, anna, [2, 4, 5])

    assert response.status_code == 200
    running = html.unescape(response.text)
    assert SUGGEST_CANCEL_URL in running
    assert SUGGESTING in running
    assert _PERCENT.search(running)
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"
    model.release.set()
    client.app.state.await_tribute_suggestions()
    done = _page(client, SUGGEST_PROGRESS_URL)
    assert _story_buttons(done) == [("button", story) for story in STORIES]
    assert len(model.prompts) == 1
    assert listed_photos(model.prompts[0]) == {2, 4, 5}


# --- AC4: failure, Cancel, a second request, another account ----------------------------


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("500 Internal Server Error"), id="model-error"),
        pytest.param("not json at all", id="unparseable"),
        pytest.param(stories(), id="no-stories"),
    ],
)
def test_a_failed_suggestion_call_says_so_and_offers_to_ask_again(client, reply):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    client.app.state.inference_override = StoryModel(reply)

    _suggest(client, anna, [1, 2, 3])
    client.app.state.await_tribute_suggestions()
    fragment = _page(client, SUGGEST_PROGRESS_URL)

    assert NO_STORIES in html.unescape(fragment)
    assert SUGGEST_URL in fragment
    assert _story_buttons(fragment) == []


def test_cancel_stops_the_suggestion_job_and_shows_no_story(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model
    assert SUGGEST_CANCEL_URL in _suggest(client, anna, [1, 2, 3]).text
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"

    cancelled = client.post(SUGGEST_CANCEL_URL)
    model.release.set()
    client.app.state.await_tribute_suggestions()

    assert cancelled.status_code == 200
    assert SUGGEST_URL in cancelled.text
    fragment = _page(client, SUGGEST_PROGRESS_URL)
    assert _story_buttons(fragment) == []
    assert not any(story in html.unescape(fragment) for story in STORIES)


def test_a_second_suggestion_request_cancels_the_first(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    model = StoryModel(stories(*STORIES), stories(*OTHER_STORIES), hold_first=True)
    client.app.state.inference_override = model
    assert SUGGEST_CANCEL_URL in _suggest(client, anna, [1, 2]).text
    assert model.entered.wait(WAIT_SECONDS), "the first suggestion call never started"

    _suggest(client, anna, [3, 4])

    second = [("button", story) for story in OTHER_STORIES]
    assert _wait_for(lambda: _story_buttons(_page(client, SUGGEST_PROGRESS_URL)) == second)
    model.release.set()
    assert _wait_for(lambda: model.answered == 2)
    client.app.state.await_tribute_suggestions()
    time.sleep(0.3)  # proves the first job's stories do NOT come back
    assert _story_buttons(_page(client, SUGGEST_PROGRESS_URL)) == second


@pytest.fixture
def accounts(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    app = create_app(settings)
    clients = []
    for login in ("review_anna", "review_ben"):
        account = TestClient(app, follow_redirects=False)
        assert account.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
        clients.append(account)
    yield app, clients[0], clients[1]
    _release(app)
    app.state.await_tribute_suggestions()


def test_another_account_sees_and_stops_nothing_of_a_suggestion_job(accounts):
    app, owner, other = accounts
    anna = add_person_photos(app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*STORIES), hold_first=True)
    app.state.inference_override = model
    assert SUGGEST_CANCEL_URL in _suggest(owner, anna, [1, 2, 3]).text
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"

    seen = html.unescape(other.get(SUGGEST_PROGRESS_URL).text)
    other.post(SUGGEST_CANCEL_URL)
    model.release.set()
    app.state.await_tribute_suggestions()

    assert SUGGEST_CANCEL_URL not in seen and SUGGESTING not in seen and ANNA not in seen
    assert _story_buttons(owner.get(SUGGEST_PROGRESS_URL).text) == [
        ("button", story) for story in STORIES]


# --- AC5: what Create accepts and refuses -----------------------------------------------


def test_create_with_two_photos_and_a_1000_character_story_is_accepted(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 7)})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [5, 2])},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model
    messy = "  " + LONGEST_STORY.replace(" ", " \n\t ", 5) + "  "

    response = _create(client, anna, [2, 5], messy)

    assert response.status_code == 303
    assert model.writing_prompts, "no tribute was written"
    assert listed_photos(model.writing_prompts[0]) == {2, 5}
    assert [params.get("prompt") for params in stored_tributes(_conn(client)).values()] == [
        LONGEST_STORY]


def test_create_with_24_chosen_photos_is_accepted(client):
    anna = _anna_with_30_photos(_conn(client))
    chosen = list(range(1, 25))
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, chosen)},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model

    response = _create(client, anna, chosen, STORY)

    assert response.status_code == 303
    assert model.writing_prompts, "no tribute was written"
    assert listed_photos(model.writing_prompts[0]) == set(chosen)


@pytest.mark.parametrize(
    ("photo_ids", "prompt"),
    [
        pytest.param([1], STORY, id="one-photo"),
        pytest.param(list(range(1, 26)), STORY, id="25-photos"),
        pytest.param([1, 41], STORY, id="another-persons-photo"),
        pytest.param([1, 31], STORY, id="uncaptioned-photo"),
        pytest.param([1, 32], STORY, id="near-duplicate-member"),
        pytest.param([1, 2], f"{LONGEST_STORY}k", id="1001-character-story"),
    ],
)
def test_create_is_refused_with_422_and_starts_nothing(client, photo_ids, prompt):
    anna = _anna_with_30_photos(_conn(client))
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, photo_ids)})
    client.app.state.inference_override = model

    response = _create(client, anna, photo_ids, prompt)

    assert response.status_code == 422
    assert response.text.strip(), "the refusal gives no reason"
    assert client.app.state.tribute_job is None
    assert model.writing_prompts == []
    assert stored_tributes(_conn(client)) == {}


# --- AC6: the tribute is written from the chosen photos only ----------------------------


def test_a_tribute_is_written_from_the_chosen_photos_led_by_the_story(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 11)})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [9, 3, 6])},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model

    assert _create(client, anna, [3, 6, 9], STORY).status_code == 303

    assert model.writing_prompts, "no tribute was written"
    assert listed_photos(model.writing_prompts[0]) == {3, 6, 9}
    assert STORY in model.writing_prompts[0]
    tributes = stored_tributes(_conn(client))
    assert [params.get("prompt") for params in tributes.values()] == [STORY]
    assert [photo_ids_for_group(_conn(client), group_id) for group_id in tributes] == [[9, 3, 6]]


def test_a_photo_the_model_adds_is_not_stored_in_the_tribute(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 11)})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [9, 4, 3, 6])},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model

    assert _create(client, anna, [3, 6, 9], STORY).status_code == 303

    tributes = stored_tributes(_conn(client))
    assert [photo_ids_for_group(_conn(client), group_id) for group_id in tributes] == [[9, 3, 6]]


# --- AC8: several tributes for one person -----------------------------------------------


def test_a_second_tribute_for_the_same_person_is_added_beside_the_first(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    first = store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                          person_id=anna, person_name=ANNA)
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(CAKE_TITLE, CAKE_TEXT, [4, 3])}, russian={CAKE_TITLE: CAKE_RU})

    assert _create(client, anna, [3, 4], STORY).status_code == 303

    tributes = stored_tributes(conn)
    assert first in tributes and len(tributes) == 2
    assert {params["person_id"] for params in tributes.values()} == {anna}
    grid = _page(client)
    assert LEGEND_TITLE in grid and CAKE_TITLE in grid


# --- AC9: the story is the new tribute's film idea --------------------------------------


def _only_tribute(client) -> int:
    tributes = list(stored_tributes(_conn(client)))
    assert len(tributes) == 1, f"{len(tributes)} tributes are stored"
    return tributes[0]


def test_a_new_tributes_film_idea_is_its_story_in_the_open_customize_fold(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])}, russian={CAKE_TITLE: CAKE_RU})

    assert _create(client, anna, [1, 2, 3], STORY).status_code == 303

    assert read_idea(_conn(client), _only_tribute(client)) == STORY
    film = _page(client, "/feed/memory-0")
    assert re.search(r'<details class="feed-customize"\s+open', film)
    field = re.search(r'<textarea name="idea"[^>]*>(.*?)</textarea>', film, re.DOTALL)
    assert field is not None and html.unescape(field.group(1)) == STORY


def test_a_tribute_made_with_no_story_has_its_description_as_film_idea(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])}, russian={CAKE_TITLE: CAKE_RU})

    assert _create(client, anna).status_code == 303

    assert read_idea(_conn(client), _only_tribute(client)) == CAKE_TEXT


# --- AC11: a create with only the person, as before -------------------------------------


def test_a_create_with_only_the_person_makes_a_birthday_tribute_of_24_spread_photos(client):
    conn = _conn(client)
    anna = _anna_with_30_photos(conn)
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)
    spread = _even_24(list(range(1, 31)))
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, spread)},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model

    assert _create(client, anna).status_code == 303

    assert model.writing_prompts, "no tribute was written"
    assert listed_photos(model.writing_prompts[0]) == set(spread)
    assert "birthday" in model.writing_prompts[0].casefold()
    tributes = stored_tributes(conn)
    assert len(tributes) == 2
    assert all("prompt" not in params for params in tributes.values())


def test_a_blank_story_is_no_story(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 6)})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])},
                         russian={CAKE_TITLE: CAKE_RU})
    client.app.state.inference_override = model

    assert _create(client, anna, [1, 2, 3], "  \n\t  ").status_code == 303

    assert model.writing_prompts, "no tribute was written"
    assert listed_photos(model.writing_prompts[0]) == {1, 2, 3}
    assert "birthday" in model.writing_prompts[0].casefold()
    assert [params.get("prompt") for params in stored_tributes(_conn(client)).values()] == [None]
