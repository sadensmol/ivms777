"""The Tributes pages (design §11, §13): the grid, the picker, the review page, the story
suggestions, Create with its checks, progress and Cancel, and the Russian interface."""

import html
import re
import time
from collections.abc import Callable
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, photo_ids_for_group, replace_memories
from albums.tribute import SUGGESTING
from config import Settings
from feed.ideas import read_idea
from tests.factories import add_person, add_photo
from tests.pages import Page, has_cyrillic, main, section, store_language, visible_text
from tests.test_tribute import (
    ANNA,
    BEN,
    CAKE_RU,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    OWNER,
    SIGNATURE,
    STORIES,
    STORY,
    StoryModel,
    TributeModel,
    add_person_photos,
    answer,
    listed_photos,
    store_tribute,
    stored_tributes,
    stories,
)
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


def _choices(body: str, name: str) -> set[str]:
    """The values a user can pick for the control `name`: its options and its inputs."""
    options = Page(section(body, "select", name=name)).find_all("option")
    return {e.attrs.get("value", "") for e in options + Page(body).controls(name)}


def _names(body: str, name: str) -> bool:
    page = Page(body)
    return name in page.text or any(name in v for e in page.elements for v in e.attrs.values())


def _close_origins(body: str) -> set[str]:
    return {e.attrs["data-origin"] for e in Page(body).elements if "data-origin" in e.attrs}


class _IdeaFold(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.folds: list[bool] = []
        self.open_around_idea = False

    def handle_starttag(self, tag, attrs):
        if tag == "details":
            self.folds.append("open" in dict(attrs))
        elif tag == "textarea" and dict(attrs).get("name") == "idea":
            self.open_around_idea = any(self.folds)

    def handle_endtag(self, tag):
        if tag == "details" and self.folds:
            self.folds.pop()


def _idea_fold_is_open(body: str) -> bool:
    parsed = _IdeaFold()
    parsed.feed(body)
    return parsed.open_around_idea


def _story_buttons(body: str) -> list[tuple[str, str]]:
    parsed = StoryButtons()
    parsed.feed(body)
    return parsed.buttons


def test_the_picker_opens_the_review_page_and_offers_a_person_with_a_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3, 5: 4})
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    body = _page(client)

    picker = section(body, "form", action=REVIEW_URL)
    assert picker, "the picker is no form to the review page"
    assert Page(picker).find_all("form")[0].attrs.get("method", "").lower() == "get"
    assert str(anna) in _choices(picker, "person_id")
    options = _text(picker)
    assert re.search(rf"{ANNA}\D{{0,40}}\b5\b", options)
    assert re.search(rf"{BEN}\D{{0,40}}\b2\b", options)


def test_the_review_page_shows_every_usable_photo_with_the_default_24_checked(client):
    anna = _anna_with_30_photos(_conn(client))

    body = _page(client, f"{REVIEW_URL}?person_id={anna}")

    assert ANNA in _text(main(body))
    boxes = _checkboxes(body)
    every = list(range(1, 31))
    assert [value for value, _ in boxes] == every
    assert [value for value, checked in boxes if checked] == _even_24(every)
    assert TRIBUTES_URL in Page(body).links()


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


def test_suggest_answers_at_once_with_stage_and_cancel_then_shows_three_story_buttons(client):
    anna = add_person_photos(_conn(client), ANNA, {pid: pid for pid in range(1, 7)})
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model

    response = _suggest(client, anna, [2, 4, 5])

    assert response.status_code == 200
    assert SUGGEST_CANCEL_URL in Page(response.text).targets()
    running = _text(response.text)
    assert SUGGESTING in running
    assert _PERCENT.search(running)
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"
    model.release.set()
    client.app.state.await_tribute_suggestions()
    done = _page(client, SUGGEST_PROGRESS_URL)
    assert _story_buttons(done) == [("button", story) for story in STORIES]
    assert len(model.prompts) == 1
    assert listed_photos(model.prompts[0]) == {2, 4, 5}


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

    assert NO_STORIES in _text(fragment)
    assert SUGGEST_URL in Page(fragment).targets()
    assert _story_buttons(fragment) == []


def test_a_running_suggestion_job_shows_a_progress_bar_at_its_percent_with_cancel(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model
    try:
        running = _suggest(client, anna, [1, 2, 3]).text
    finally:
        model.release.set()
        client.app.state.await_tribute_suggestions()

    shown = _PERCENT.search(_text(running))
    assert shown
    bars = Page(running).find_all("progress")
    assert len(bars) == 1
    assert float(bars[0].attrs.get("value", "nan")) == float(shown.group().rstrip("% "))
    assert float(bars[0].attrs.get("max", "nan")) == 100
    assert SUGGEST_CANCEL_URL in Page(running).targets()


def test_suggest_again_stands_apart_from_the_story_buttons(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    client.app.state.inference_override = StoryModel(stories(*STORIES))
    _suggest(client, anna, [1, 2, 3])
    client.app.state.await_tribute_suggestions()

    page = Page(_page(client, SUGGEST_PROGRESS_URL))

    cards = [e for e in page.find_all("button") if "data-prompt" in e.attrs]
    again = [e for e in page.find_all("button") if e.attrs.get("hx-post") == SUGGEST_URL]
    assert [card.attrs["data-prompt"] for card in cards] == list(STORIES)
    assert len(again) == 1
    assert any(
        all(any(inner is card for inner in group.descendants) for card in cards)
        and not any(inner is again[0] for inner in group.descendants)
        for group in page.elements
    ), "Suggest again sits among the story buttons"


def test_cancel_stops_the_suggestion_job_and_shows_no_story(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model
    assert SUGGEST_CANCEL_URL in Page(_suggest(client, anna, [1, 2, 3]).text).targets()
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"

    cancelled = client.post(SUGGEST_CANCEL_URL)
    model.release.set()
    client.app.state.await_tribute_suggestions()

    assert cancelled.status_code == 200
    assert SUGGEST_URL in Page(cancelled.text).targets()
    fragment = _page(client, SUGGEST_PROGRESS_URL)
    assert _story_buttons(fragment) == []
    assert not any(story in _text(fragment) for story in STORIES)


def test_a_second_suggestion_request_cancels_the_first(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    model = StoryModel(stories(*STORIES), stories(*OTHER_STORIES), hold_first=True)
    client.app.state.inference_override = model
    assert SUGGEST_CANCEL_URL in Page(_suggest(client, anna, [1, 2]).text).targets()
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
    assert SUGGEST_CANCEL_URL in Page(_suggest(owner, anna, [1, 2, 3]).text).targets()
    assert model.entered.wait(WAIT_SECONDS), "the suggestion call never started"

    seen = other.get(SUGGEST_PROGRESS_URL).text
    other.post(SUGGEST_CANCEL_URL)
    model.release.set()
    app.state.await_tribute_suggestions()

    assert SUGGEST_CANCEL_URL not in Page(seen).targets()
    assert SUGGESTING not in _text(seen)
    assert not _names(seen, ANNA)
    assert _story_buttons(owner.get(SUGGEST_PROGRESS_URL).text) == [
        ("button", story) for story in STORIES]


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
    assert LEGEND_TITLE in _text(grid) and CAKE_TITLE in _text(grid)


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
    assert _idea_fold_is_open(film)
    assert [field.text for field in Page(film).controls("idea")] == [STORY]


def test_a_tribute_made_with_no_story_has_its_description_as_film_idea(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])}, russian={CAKE_TITLE: CAKE_RU})

    assert _create(client, anna).status_code == 303

    assert read_idea(_conn(client), _only_tribute(client)) == CAKE_TEXT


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


CARA = "Cara"
PROGRESS_URL = "/organize/tributes/progress"
CANCEL_URL = "/organize/tributes/cancel"
BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."


def _main_text(body: str) -> str:
    return html.unescape(visible_text(main(body)))


def _start_create(client, person_id: int):
    return client.post(CREATE_URL, data={"person_id": str(person_id)}, follow_redirects=False)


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


def test_the_tributes_page_shows_every_tribute_and_no_memory(client, grid):
    ben = add_person_photos(_conn(client), BEN, {6: 3, 7: 4})
    store_tribute(_conn(client), title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[6, 7],
                  person_id=ben, person_name=BEN)

    body = _page(client)

    assert "selected" in Page(body).find_all("option", value="tributes")[0].attrs
    text = _text(body)
    assert CAKE_TITLE in text and LEGEND_TITLE in text
    assert BEACH not in text


def test_the_memories_page_no_longer_shows_tributes(client, grid):
    body = _page(client, "/organize?by=memories")

    text = _text(body)
    assert BEACH in text
    assert CAKE_TITLE not in text
    assert "/feed/memory-1?lang=en" in Page(body).links()


def test_the_picker_lists_people_with_two_captioned_photos_and_their_count(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3}, uncaptioned=(4,))
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    add_person_photos(conn, CARA, {21: 0, 22: 1}, uncaptioned=(22,))

    body = _page(client)

    assert str(anna) in _choices(section(body, "form", action=REVIEW_URL), "person_id")
    text = _main_text(body)
    assert _lists(text, ANNA, 3)
    assert _lists(text, BEN, 2)
    assert CARA not in text


def test_the_picker_offers_a_person_who_has_a_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3, 5: 4})
    add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    text = _main_text(_page(client))

    assert _lists(text, BEN, 2)
    assert _lists(text, ANNA, 5)


def test_with_nobody_to_offer_the_page_points_to_naming_faces(client):
    add_person_photos(_conn(client), CARA, {21: 0, 22: 1}, uncaptioned=(22,))

    body = _page(client)

    assert "/people" in Page(main(body)).links()
    assert Page(body).controls("person_id") == []


def test_create_returns_at_once_shows_progress_and_then_the_tribute(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])},
                         russian={CAKE_TITLE: CAKE_RU}, hold_for=ANNA)
    client.app.state.inference_override = model

    response = _start_create(client, anna)

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"
    job = client.app.state.tribute_job
    assert job is not None and job.person_id == anna
    assert job.stage
    progress = _page(client, PROGRESS_URL)
    assert job.stage in _text(progress)
    assert _PERCENT.search(_text(progress))
    assert CANCEL_URL in Page(progress).targets() | Page(_page(client)).targets()

    model.release.set()

    assert _wait_for(lambda: _tribute_people(client) == [anna])
    client.app.state.await_tribute()
    assert CAKE_TITLE in _text(_page(client))


def test_cancel_stops_the_job_and_stores_nothing(client):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 2, 1])},
                         russian={CAKE_TITLE: CAKE_RU}, hold_for=ANNA)
    client.app.state.inference_override = model
    assert _start_create(client, anna).status_code == 303
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"

    client.post(CANCEL_URL, follow_redirects=False)
    model.release.set()

    assert _wait_for(lambda: client.app.state.tribute_job is None)
    client.app.state.await_tribute()
    assert model.text_prompts == []
    assert _tribute_people(client) == []
    assert CAKE_TITLE not in _text(_page(client))


def test_a_second_create_cancels_the_running_job_and_makes_the_new_tribute(client):
    conn = _conn(client)
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    ben = add_person_photos(conn, BEN, {11: 0, 12: 1, 13: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3]),
                          BEN: answer(LEGEND_TITLE, LEGEND_TEXT, [11, 12, 13])},
                         hold_for=ANNA)
    client.app.state.inference_override = model
    assert _start_create(client, anna).status_code == 303
    assert model.entered.wait(WAIT_SECONDS), "the writing call never started"
    first = client.app.state.tribute_job

    second = _start_create(client, ben)

    assert second.status_code == 303
    assert second.headers["location"] == TRIBUTES_URL
    assert first.cancel.is_set()
    model.release.set()
    assert _wait_for(lambda: _tribute_people(client) == [ben]
                     and client.app.state.tribute_job is None)
    client.app.state.await_tribute()
    assert _tribute_people(client) == [ben]


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("500 Internal Server Error"), id="model-error"),
        pytest.param(answer(CAKE_TITLE, "", [1, 2, 3]), id="no-description"),
    ],
)
def test_a_tribute_that_cannot_be_written_stores_nothing_and_says_so(client, reply):
    anna = add_person_photos(_conn(client), ANNA, {1: 0, 2: 1, 3: 2})
    named_before = _main_text(_page(client)).count(ANNA)
    client.app.state.inference_override = TributeModel({ANNA: reply})

    assert _start_create(client, anna).status_code == 303
    assert _wait_for(lambda: client.app.state.tribute_job is None)
    client.app.state.await_tribute()

    assert _tribute_people(client) == []
    assert _main_text(_page(client)).count(ANNA) > named_before


def test_a_tribute_card_has_its_films_and_retell(client, grid):
    body = _page(client)

    targets = Page(body).targets()
    assert {"/feed/memory-0?lang=en", "/feed/memory-0?lang=ru", "/feed/memory-0/rebuild"} <= targets


def test_closing_a_tribute_film_returns_to_the_tributes_page(client, grid):
    tribute_film = _page(client, "/feed/memory-0")
    memory_film = _page(client, "/feed/memory-1")

    assert _close_origins(tribute_film) == {TRIBUTES_URL}
    assert _close_origins(memory_film) == {"/organize?by=memories"}


def test_a_tribute_card_polls_the_tributes_page_while_its_film_is_made(client, grid):
    client.app.state.feed_building = ("memory-0", "en")
    try:
        body = _page(client)
    finally:
        client.app.state.feed_building = None

    polled = {e.attrs["hx-get"] for e in Page(body).elements if "hx-get" in e.attrs}
    assert TRIBUTES_URL in polled
    assert "/organize?by=memories" not in polled


def test_retelling_a_tribute_returns_to_the_tributes_page(client, grid):
    client.app.state.inference_override = TributeModel(
        {ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [3, 2, 1])})

    response = client.post("/feed/memory-0/rebuild", follow_redirects=False)
    client.app.state.await_build()

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL


def test_a_photo_opened_from_a_tribute_pages_within_it_and_closes_to_tributes(client, grid):
    body = _page(client, "/photo/2?ctx=album:tributes::memory-0")

    text = _text(body)
    assert CAKE_TITLE in text
    assert "2 / 3" in text
    links = Page(body).links()
    assert "/photo/3?ctx=album%3Atributes%3A%3Amemory-0" in links
    assert TRIBUTES_URL in links


STORY_TEXTS = ("One.", "Two.", "Three.")


class HiddenFields(HTMLParser):
    """Each hidden input of the page as name -> value."""

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        attributes = {name: value or "" for name, value in attrs}
        if tag == "input" and attributes.get("type") == "hidden":
            self.fields[attributes.get("name", "")] = attributes.get("value", "")


@pytest.fixture
def anna(client) -> int:
    return add_person_photos(client.app.state.context.conn, ANNA, {pid: pid for pid in range(1, 6)})


def test_the_review_form_posts_its_photos_as_a_choice(client, anna):
    parsed = HiddenFields()
    parsed.feed(client.get(f"{REVIEW_URL}?person_id={anna}").text)

    assert parsed.fields.get("choice")
    assert parsed.fields.get("person_id") == str(anna)


def test_suggest_with_no_photo_checked_is_refused_and_asks_no_model(client, anna):
    model = StoryModel(stories(*STORY_TEXTS))
    client.app.state.inference_override = model

    response = client.post(SUGGEST_URL, data={"person_id": str(anna), "choice": "photos"})
    client.app.state.await_tribute_suggestions()

    assert response.status_code == 422
    assert response.text.strip()
    assert model.prompts == []
    assert client.app.state.tribute_suggestions == {}


def test_create_with_no_photo_checked_is_refused_and_writes_nothing(client, anna):
    model = TributeModel({})
    client.app.state.inference_override = model

    response = client.post(CREATE_URL, data={"person_id": str(anna), "choice": "photos",
                                              "prompt": "A story."},
                           follow_redirects=False)
    client.app.state.await_tribute()

    assert response.status_code == 422
    assert client.app.state.tribute_job is None
    assert model.writing_prompts == []
    assert stored_tributes(client.app.state.context.conn) == {}


ENGLISH = ("Review photos", "Create tribute", "Suggest stories", "Suggest again",
           "Suggesting stories", "No story ideas could be written", "chosen", "at most",
           "Cancel")


def _english_left(text: str) -> list[str]:
    return [phrase for phrase in ENGLISH if phrase.casefold() in text.casefold()]


def test_the_tribute_picker_reads_in_russian(client):
    add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    picker = section(body, "form", action=REVIEW_URL)
    assert picker, "the picker is no form to the review page"
    buttons = Page(picker).buttons()
    assert buttons and has_cyrillic(buttons[0])
    assert _english_left(_text(picker)) == []


def test_the_review_page_reads_in_russian(client):
    anna = add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_language(client, "ru")

    body = client.get(f"{REVIEW_URL}?person_id={anna}").text

    text = _text(main(body))
    assert has_cyrillic(text)
    assert _english_left(text) == []


def test_a_running_suggestion_job_reads_in_russian(client):
    anna = add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_language(client, "ru")
    model = StoryModel(stories(*STORIES), hold_first=True)
    client.app.state.inference_override = model
    try:
        running = _text(_suggest(client, anna, [1, 2, 3]).text)
    finally:
        model.release.set()
        client.app.state.await_tribute_suggestions()

    assert has_cyrillic(running)
    assert _english_left(running) == []


def test_the_suggestions_and_their_failure_read_in_russian(client):
    anna = add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_language(client, "ru")
    client.app.state.inference_override = StoryModel(stories(*STORIES))
    _suggest(client, anna, [1, 2, 3])
    client.app.state.await_tribute_suggestions()
    done = _text(client.get(SUGGEST_PROGRESS_URL).text)
    client.app.state.inference_override = StoryModel(RuntimeError("500 Internal Server Error"))
    _suggest(client, anna, [1, 2, 3])
    client.app.state.await_tribute_suggestions()

    failed = _text(client.get(SUGGEST_PROGRESS_URL).text)

    assert has_cyrillic(done) and has_cyrillic(failed)
    assert _english_left(done) == []
    assert _english_left(failed) == []


def test_the_tributes_choice_is_named_in_russian(client):
    store_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    assert [option.text for option in Page(body).find_all("option", value="tributes")] == [
        "Посвящения"]


def test_the_story_label_its_hint_and_the_photo_reason_read_in_russian(client):
    new_step_texts = ("Your story", "Optional: leave it empty for a funny birthday tribute.",
                      "Choose 2 to 24 photos.")
    anna = add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    english = _text(main(client.get(f"{REVIEW_URL}?person_id={anna}").text))
    store_language(client, "ru")

    body = client.get(f"{REVIEW_URL}?person_id={anna}").text

    russian = _text(main(body)).casefold()
    assert [text for text in new_step_texts if text in english] == list(new_step_texts)
    assert [text for text in new_step_texts if text.casefold() in russian] == []
    field = Page(body).controls("prompt")
    assert len(field) == 1 and field[0].attrs.get("id")
    labels = Page(body).find_all("label", for_=field[0].attrs["id"])
    assert labels and has_cyrillic(labels[0].text)
