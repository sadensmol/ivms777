import json
import re
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient

from albums.memories import MemoriesOrganizer
from albums.memory_store import Memory, MemoryText, add_tribute, replace_memories
from chat.agent import find_memories
from config import Settings
from db.settings import set_setting
from inference.fakes import FakeInferenceClient
from organize.plan import build_plan
from tests.factories import add_photo
from tests.pages import Element, Page, has_cyrillic, store_language
from tests.test_tribute import (
    ANNA,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    OWNER,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
    stored_tributes,
)
from web.app import create_app


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-12T1{pid}:00:00")
    with TestClient(app) as test_client:
        yield test_client


def test_memories_is_in_the_dropdown(client):
    [grouping] = [c for c in Page(client.get("/organize?by=memories").text).controls("by")
                  if c.tag == "select"]
    assert {(o.attrs.get("value"), o.text) for o in grouping.descendants if o.tag == "option"} >= {
        ("memories", "Memories")}


def test_empty_state_prompts_a_first_build(client):
    body = client.get("/organize?by=memories").text
    assert "Rebuild memories" in Page(body).buttons()


def test_progress_endpoint_reports_percent_while_building(client):
    client.app.state.memories_building = True
    client.app.state.memories_progress = {"done": 3, "total": 10}
    body = client.get("/organize/memories/progress").text
    assert "3/10 (30%)" in Page(body).text


def test_progress_endpoint_refreshes_the_page_when_done(client):
    client.app.state.memories_building = False
    response = client.get("/organize/memories/progress")
    assert response.headers.get("HX-Refresh") == "true"


def test_rebuild_builds_and_shows_the_memory(client):
    client.app.state.queue_inference([json.dumps(
        {"action": "answer", "keep": True, "title": "Beach day",
         "description": "An afternoon by the water.", "drop_photo_ids": []}
    )])
    client.post("/organize/memories/rebuild", follow_redirects=False)
    client.app.state.await_build()  # join the background build thread
    assert "Beach day" in _card_titles(client.get("/organize?by=memories").text)


PASSWORD = "pass8chr"
FIRST_LOGIN = "memories_first"
SECOND_LOGIN = "memories_second"
FIRST_ACCOUNT, SECOND_ACCOUNT = 1, 2
SIGNATURE = "qa-signature"
FEED_RUN = 5
# The first account's memories, keyed by size: the woods walk (3 photos) is memory-0 and
# the beach day (2) memory-1. The second account's one memory is its own memory-0.
FIRST_BUILDING = ("memory-0", "en")
FIRST_QUEUED = ("memory-1", "ru")
SECOND_BUILDING = ("memory-0", "en")


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert client.post("/signup", data={"login": login, "password": PASSWORD},
                       follow_redirects=False).status_code == 303
    return client


def _photos(conn, owner_id: int, photo_ids: list[int]) -> None:
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"m{photo_id}",
                  thumb_key=f"{photo_id}.jpg", shot_at=f"2025-07-12T1{photo_id % 10}:00:00")


class TestMemoryDeletePerAccount:
    """A logged-in account deletes its own memory by its stored id (design §3.2, §11, §13), whatever its account id, and its delete never moves or stops another account's film."""

    @pytest.fixture
    def app(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.require_login = True
        return create_app(settings)

    @pytest.fixture
    def accounts(self, app) -> dict:
        """Both accounts logged in; the first has two memories, the second has one."""
        _account(app, FIRST_LOGIN)
        second = _account(app, SECOND_LOGIN)
        conn = app.state.context.conn
        _photos(conn, FIRST_ACCOUNT, [1, 2])
        _photos(conn, FIRST_ACCOUNT, [3, 4, 5])
        replace_memories(conn, FIRST_ACCOUNT, [
            Memory("Beach day", "A warm afternoon by the water.", [1, 2], SIGNATURE),
            Memory("Woods walk", "Rain all day in the woods.", [3, 4, 5], SIGNATURE),
        ])
        _photos(conn, SECOND_ACCOUNT, [21, 22])
        replace_memories(conn, SECOND_ACCOUNT, [
            Memory("Lake trip", "A cold swim at dawn.", [21, 22], SIGNATURE),
        ])
        second_memory = conn.execute(
            "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'", (SECOND_ACCOUNT,)
        ).fetchone()["id"]
        return {"second": second, "conn": conn, "second_memory": second_memory}

    def test_a_second_account_deletes_its_own_memory(self, accounts):
        response = accounts["second"].post(
            f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

        assert response.status_code == 303
        assert accounts["conn"].execute(
            "SELECT 1 FROM groups WHERE id = ?", (accounts["second_memory"],)).fetchone() is None

    def test_a_memory_delete_leaves_another_accounts_running_and_queued_films_alone(self, app, accounts):
        state = app.state
        state.feed_run = FEED_RUN
        state.feed_building, state.feed_owner = FIRST_BUILDING, FIRST_ACCOUNT
        state.feed_queued, state.feed_queued_owner = FIRST_QUEUED, FIRST_ACCOUNT

        response = accounts["second"].post(
            f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

        assert response.status_code == 303
        assert state.feed_run == FEED_RUN
        assert (state.feed_building, state.feed_owner) == (FIRST_BUILDING, FIRST_ACCOUNT)
        assert (state.feed_queued, state.feed_queued_owner) == (FIRST_QUEUED, FIRST_ACCOUNT)

    def test_a_memory_delete_stops_the_accounts_own_film_of_that_memory(self, app, accounts):
        state = app.state
        state.feed_run = FEED_RUN
        state.feed_building, state.feed_owner = SECOND_BUILDING, SECOND_ACCOUNT

        response = accounts["second"].post(
            f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

        assert response.status_code == 303
        assert state.feed_run > FEED_RUN
        assert state.feed_building is None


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
def client_delete(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client
        model = test_client.app.state.inference_override
        if isinstance(model, TributeModel):
            model.release.set()
        test_client.app.state.await_tribute()
        test_client.app.state.await_build()


def _conn(client_delete):
    return client_delete.app.state.context.conn


@pytest.fixture
def grid(client_delete) -> dict[str, int]:
    """Anna's tribute and two memories; title -> stored group id."""
    conn = _conn(client_delete)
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


def _page(client_delete, url: str) -> str:
    response = client_delete.get(url)
    assert response.status_code == 200
    return response.text


def _delete_url(group_id: int) -> str:
    return f"/organize/memories/{group_id}/delete"


def _delete(client_delete, group_id: int, headers: dict[str, str] | None = None):
    return client_delete.post(_delete_url(group_id), headers=headers, follow_redirects=False)


def _card_titles(body: str) -> list[str]:
    return [heading.text for heading in Page(body).find_all("h2")]


def _card(body: str, title: str) -> Element:
    """The smallest section of the page whose heading is `title`."""
    cards = [
        element for element in Page(body).find_all("section")
        if any(e.tag == "h2" and e.text == title for e in element.descendants)
    ]
    assert cards, f"no card shows {title!r}"
    return min(cards, key=lambda card: len(card.descendants))


def _delete_form(card: Element) -> Element:
    """The card's form that posts to a memory's delete route."""
    for form in (e for e in card.descendants if e.tag == "form"):
        if re.fullmatch(r"/organize/memories/\d+/delete", form.attrs.get("action", "")):
            return form
    raise AssertionError("the card has no delete form")


def _delete_action(card: Element) -> str:
    return _delete_form(card).attrs["action"]


def _titles(client_delete) -> set[str]:
    return {row["name"] for row in _conn(client_delete).execute(
        "SELECT name FROM groups WHERE kind = 'memory'")}


def _wait_for(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_every_memory_card_has_a_delete_form_for_its_own_memory(client_delete, grid):
    body = _page(client_delete, MEMORIES_URL)

    for title in (BEACH, WOODS):
        form = _delete_form(_card(body, title))
        assert form.attrs["action"] == _delete_url(grid[title])
        assert form.attrs.get("method", "").lower() == "post"
        assert "Delete" in form.text


def test_every_tribute_card_has_a_delete_form_for_its_own_tribute(client_delete, grid):
    body = _page(client_delete, TRIBUTES_URL)

    form = _delete_form(_card(body, CAKE_TITLE))
    assert form.attrs["action"] == _delete_url(grid[CAKE_TITLE])
    assert "Delete" in form.text


def test_the_delete_asks_first_and_says_films_notes_narration_go_and_photos_stay(client_delete, grid):
    form = _delete_form(_card(_page(client_delete, MEMORIES_URL), WOODS))

    questions = [e.attrs["hx-confirm"] for e in (form, *form.descendants) if "hx-confirm" in e.attrs]
    assert questions, "the delete asks no confirmation"
    question = questions[0].casefold()
    for word in ("film", "note", "narration", "photo"):
        assert word in question, word


def test_a_deleted_memory_is_gone_from_its_grid_and_chat_search_and_its_photos_stay(
        client_delete, grid):
    response = _delete(client_delete, grid[WOODS])

    assert response.status_code == 303
    titles = _card_titles(_page(client_delete, MEMORIES_URL))
    assert WOODS not in titles and BEACH in titles
    assert find_memories(_conn(client_delete), OWNER, "rain") == []
    assert _conn(client_delete).execute(
        "SELECT count(*) AS n FROM photos WHERE id IN (13, 14, 15)").fetchone()["n"] == 3


def test_after_a_delete_each_remaining_film_link_opens_its_own_memory(client_delete, grid):
    assert _delete(client_delete, grid[WOODS]).status_code == 303

    for url, title in ((MEMORIES_URL, BEACH), (TRIBUTES_URL, CAKE_TITLE)):
        card = _card(_page(client_delete, url), title)
        films = [
            e.attrs["href"] for e in card.descendants
            if e.tag == "a" and re.fullmatch(r"/feed/memory-\d+\?lang=en", e.attrs.get("href", ""))
        ]
        assert films, title
        assert title in Page(_page(client_delete, films[0])).text
    assert _titles(client_delete) == {BEACH, CAKE_TITLE}


def test_a_stale_page_deletes_the_memory_its_card_showed_after_the_keys_shift(client_delete, grid):
    stale = _page(client_delete, MEMORIES_URL)
    woods_action = _delete_action(_card(stale, WOODS))
    beach_action = _delete_action(_card(stale, BEACH))
    assert client_delete.post(woods_action, follow_redirects=False).status_code == 303

    response = client_delete.post(beach_action, follow_redirects=False)

    assert response.status_code == 303
    assert _titles(client_delete) == {CAKE_TITLE}


def test_a_stale_page_deletes_its_memory_after_the_first_card_went(client_delete, grid):
    tribute_action = _delete_action(_card(_page(client_delete, TRIBUTES_URL), CAKE_TITLE))
    woods_action = _delete_action(_card(_page(client_delete, MEMORIES_URL), WOODS))
    assert client_delete.post(tribute_action, follow_redirects=False).status_code == 303

    response = client_delete.post(woods_action, follow_redirects=False)

    assert response.status_code == 303
    assert _titles(client_delete) == {BEACH}


def test_after_a_tribute_is_deleted_its_person_is_in_the_picker_again(client_delete, grid):
    anna = stored_tributes(_conn(client_delete))[grid[CAKE_TITLE]]["person_id"]

    assert _delete(client_delete, grid[CAKE_TITLE]).status_code == 303

    [picker] = Page(_page(client_delete, TRIBUTES_URL)).controls("person_id")
    offered = [e.attrs.get("value") for e in picker.descendants if e.tag == "option"]
    assert str(anna) in offered


def test_after_a_tribute_is_deleted_create_writes_a_new_tribute_for_that_person(client_delete, grid):
    old_id = grid[CAKE_TITLE]
    anna = stored_tributes(_conn(client_delete))[old_id]["person_id"]
    client_delete.app.state.inference_override = TributeModel(
        {ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [4, 3, 2, 1])})
    assert _delete(client_delete, old_id).status_code == 303

    response = client_delete.post(CREATE_TRIBUTE_URL, data={"person_id": str(anna)},
                           follow_redirects=False)

    assert response.status_code == 303
    assert _wait_for(lambda: [params["person_id"] for params in
                              stored_tributes(_conn(client_delete)).values()] == [anna]
                     and client_delete.app.state.tribute_job is None)
    client_delete.app.state.await_tribute()
    assert LEGEND_TITLE in Page(_page(client_delete, TRIBUTES_URL)).text
    assert old_id not in stored_tributes(_conn(client_delete))


def test_a_memory_delete_returns_to_the_memories_grid(client_delete, grid):
    response = _delete(client_delete, grid[WOODS])

    assert response.status_code == 303
    assert response.headers["location"] == MEMORIES_URL


def test_a_tribute_delete_returns_to_the_tributes_grid(client_delete, grid):
    response = _delete(client_delete, grid[CAKE_TITLE])

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL


def test_an_htmx_delete_reloads_the_page_in_place(client_delete, grid):
    response = _delete(client_delete, grid[WOODS], headers=HTMX)

    assert response.status_code == 200
    assert response.headers.get("HX-Refresh") == "true"
    assert WOODS not in _titles(client_delete)


def test_deleting_an_already_deleted_tribute_answers_404_and_changes_nothing(client_delete, grid):
    assert _delete(client_delete, grid[CAKE_TITLE]).status_code == 303

    response = _delete(client_delete, grid[CAKE_TITLE])

    assert response.status_code == 404
    assert _titles(client_delete) == {BEACH, WOODS}


def test_the_delete_control_is_disabled_while_memories_are_rebuilt_or_retold(client_delete, grid):
    client_delete.app.state.memories_building = True

    form = _delete_form(_card(_page(client_delete, MEMORIES_URL), WOODS))

    assert all("disabled" in e.attrs for e in form.descendants if e.tag == "button")
    assert any(e.tag == "button" for e in form.descendants)


def test_a_delete_while_memories_are_rebuilt_deletes_nothing_and_returns_to_the_grid(
        client_delete, grid):
    client_delete.app.state.memories_building = True

    response = _delete(client_delete, grid[WOODS])

    assert response.status_code == 303
    assert response.headers["location"] == MEMORIES_URL
    assert _titles(client_delete) == {BEACH, WOODS, CAKE_TITLE}


def test_a_tribute_delete_while_a_retelling_runs_deletes_nothing_and_returns_to_tributes(
        client_delete, grid):
    client_delete.app.state.memories_building = True

    response = _delete(client_delete, grid[CAKE_TITLE])

    assert response.status_code == 303
    assert response.headers["location"] == TRIBUTES_URL
    assert _titles(client_delete) == {BEACH, WOODS, CAKE_TITLE}


def test_deleting_a_memory_whose_film_is_made_stops_that_film(client_delete, grid):
    state = client_delete.app.state
    state.feed_run = 5
    state.feed_building = (WOODS_KEY, "en")
    state.feed_progress = {"stage": "composing the music", "fraction": 0.4}

    assert _delete(client_delete, grid[WOODS]).status_code == 303

    assert state.feed_run > 5
    assert state.feed_building is None
    assert state.feed_progress == {}


def test_deleting_a_memory_whose_film_waits_drops_that_film(client_delete, grid):
    state = client_delete.app.state
    state.feed_run = 5
    state.feed_building = (TRIBUTE_KEY, "en")
    state.feed_queued = (WOODS_KEY, "ru")

    assert _delete(client_delete, grid[WOODS]).status_code == 303

    assert state.feed_queued is None
    assert state.feed_building == (TRIBUTE_KEY, "en")
    assert state.feed_run == 5


def test_a_waiting_film_of_another_memory_still_waits_for_that_memory(client_delete, grid):
    state = client_delete.app.state
    state.feed_run = 5
    state.feed_building = (WOODS_KEY, "en")
    state.feed_queued = (BEACH_KEY, "en")

    assert _delete(client_delete, grid[WOODS]).status_code == 303

    assert state.feed_queued == (BEACH_KEY_AFTER_WOODS, "en")
    assert BEACH in Page(_page(client_delete, f"/feed/{state.feed_queued[0]}")).text


def test_a_film_of_another_memory_being_made_goes_on_for_that_memory(client_delete, grid):
    state = client_delete.app.state
    state.feed_run = 5
    state.feed_building = (BEACH_KEY, "en")
    state.feed_progress = {"stage": "composing the music", "fraction": 0.4}

    assert _delete(client_delete, grid[WOODS]).status_code == 303

    assert state.feed_run == 5
    assert state.feed_building == (BEACH_KEY_AFTER_WOODS, "en")
    assert state.feed_progress == {"stage": "composing the music", "fraction": 0.4}


def test_the_delete_control_and_its_confirmation_are_russian(client_delete, grid):
    store_language(client_delete, "ru")

    form = _delete_form(_card(_page(client_delete, MEMORIES_URL), WOODS))

    label = form.text
    assert has_cyrillic(label)
    assert "Delete" not in label
    questions = [e.attrs["hx-confirm"] for e in (form, *form.descendants) if "hx-confirm" in e.attrs]
    assert questions, "the delete asks no confirmation"
    assert has_cyrillic(questions[0])
    for english in ("film", "note", "photo", "Delete"):
        assert english not in questions[0], english


FIRST_LOGIN_owner = "memdel_first"


SECOND_LOGIN_owner = "memdel_second"


FIRST_TITLE = "First account's beach"


SECOND_TITLE = "Second account's woods"


SIGNATURE_owner = "sig"


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


def _sign_up(app, login: str) -> TestClient:
    client = TestClient(app, follow_redirects=False)
    assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
    return client


def _account_id(app, login: str) -> int:
    return int(app.state.context.conn.execute(
        "SELECT id FROM accounts WHERE login = ?", (login,)).fetchone()["id"])


def _memory_of(app, owner_id: int, title: str, first_photo: int) -> int:
    conn = app.state.context.conn
    photo_ids = [first_photo, first_photo + 1]
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"md{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="a day out",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")
    replace_memories(conn, owner_id, [Memory(title, "A day out.", photo_ids, SIGNATURE_owner)])
    return int(conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory' AND name = ?",
        (owner_id, title)).fetchone()["id"])


def _memory_exists(app, group_id: int) -> bool:
    return app.state.context.conn.execute(
        "SELECT 1 FROM groups WHERE id = ? AND kind = 'memory'", (group_id,)).fetchone() is not None


@pytest.fixture
def two_accounts(app) -> tuple[int, int, TestClient]:
    """Each account's memory id, and a client signed in as the second account."""
    _sign_up(app, FIRST_LOGIN_owner)
    second = _sign_up(app, SECOND_LOGIN_owner)
    first_memory = _memory_of(app, _account_id(app, FIRST_LOGIN_owner), FIRST_TITLE, 1)
    second_memory = _memory_of(app, _account_id(app, SECOND_LOGIN_owner), SECOND_TITLE, 11)
    return first_memory, second_memory, second


def test_an_account_cannot_delete_another_accounts_memory(app, two_accounts):
    first_memory, _, second = two_accounts

    response = second.post(f"/organize/memories/{first_memory}/delete")

    assert response.status_code == 404
    assert _memory_exists(app, first_memory)


def test_an_account_deletes_its_own_memory(app, two_accounts):
    first_memory, second_memory, second = two_accounts

    response = second.post(f"/organize/memories/{second_memory}/delete")

    assert response.status_code == 303
    assert not _memory_exists(app, second_memory)
    assert _memory_exists(app, first_memory)


OWNER_lang = 1


LANGUAGE_KEY = "ui_language"


WHEN = "2026-12-02T09:00:00Z"


TITLE = "Trip to Borjomi"


DESCRIPTION = "A day in Borjomi park."


RUSSIAN = MemoryText(title="Поездка в Боржоми", description="День в парке Боржоми.")


OTHER_TITLE = "Tbilisi evening"


OTHER_DESCRIPTION = "Old town at night."


OTHER_RUSSIAN = MemoryText(title="Вечер в Тбилиси", description="Старый город ночью.")


TRIBUTE_TITLE = "Happy birthday, Anna"


TRIBUTE_STORY = "Anna is the hero of every summer."


TRIBUTE_RUSSIAN = MemoryText(title="С днём рождения, Анна",
                             description="Анна — героиня каждого лета.")


OTHER_TRIBUTE_TITLE = "Happy birthday, Boris"


OTHER_TRIBUTE_STORY = "Boris never misses a sunrise."


UNSAFE_RUSSIAN = MemoryText(title="Дождь & <гроза>", description='<b>ливень</b> "в лесу"')


FIRST_PHOTOS = [1, 2, 3]


SECOND_PHOTOS = [4, 5]


class RecordingModels:
    """A models client that records every call and answers none of them."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str):
        def call(*args, **kwargs):
            self.calls.append(name)
            raise RuntimeError(f"unexpected models call: {name}")
        return call


@pytest.fixture
def models(monkeypatch) -> RecordingModels:
    recorder = RecordingModels()
    monkeypatch.setattr(Settings, "build_models_client", lambda self: recorder)
    return recorder


@pytest.fixture
def inference(monkeypatch) -> FakeInferenceClient:
    fake = FakeInferenceClient(responses=["yes"] * 4, streams=[["Here is your memory."]] * 4)
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (fake, "fake"))
    return fake


@pytest.fixture
def make_client(settings, models, inference):
    stack = ExitStack()

    def make(memories: Sequence[Memory], tributes: Sequence[Memory] = ()) -> TestClient:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        app = create_app(settings)
        conn = app.state.context.conn
        for pid in range(1, 9):
            add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                      caption=f"caption {pid}", shot_at=f"2025-07-1{pid}T10:00:00")
        replace_memories(conn, OWNER_lang, list(memories))
        for tribute in tributes:
            add_tribute(conn, OWNER_lang, tribute)
        return stack.enter_context(TestClient(app))

    with stack:
        yield make


def _memory(title: str, description: str, photo_ids: list[int],
            texts: dict[str, MemoryText]) -> Memory:
    return Memory(title, description, photo_ids, "sig", texts=texts)


def _tribute(title: str, story: str, photo_id: int, texts: dict[str, MemoryText]) -> Memory:
    return Memory(title, story, [photo_id], "sig", kind="tribute", texts=texts,
                  person_id=photo_id, person_name=title.rsplit(" ", 1)[-1])


@pytest.fixture
def client_lang(make_client) -> TestClient:
    return make_client(
        [_memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN})],
        [_tribute(TRIBUTE_TITLE, TRIBUTE_STORY, 6, {"ru": TRIBUTE_RUSSIAN})],
    )


def _set_language(client_lang: TestClient, language: str) -> None:
    set_setting(client_lang.app.state.context.conn, OWNER_lang, LANGUAGE_KEY, language)


def _cards(body: str) -> list[tuple[str, str]]:
    elements = Page(body).elements
    cards = []
    for section in (e for e in elements if e.tag == "section"):
        headings = [e for e in section.descendants if e.tag == "h2"]
        if not headings:
            continue
        after = elements.index(headings[0]) + len(headings[0].descendants) + 1
        if after < len(elements) and elements[after].tag == "p":
            cards.append((headings[0].text, elements[after].text))
    return cards


def _header(body: str, expected: MemoryText, english: MemoryText) -> bool:
    shown = Page(body).text
    return (expected.title in shown and expected.description in shown
            and english.title not in shown)


def _streamed_cards(body: str) -> list[tuple[str, str]]:
    events = re.findall(r"event: memory\ndata: (.*)\n", body)
    assert events, "the chat answer carries no memory card"
    return [card for event in events for card in _cards(json.loads(event)["html"])]


def test_the_russian_interface_shows_the_russian_memory_text_on_the_grid(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description)]
    assert TITLE not in Page(body).text
    assert DESCRIPTION not in Page(body).text


def test_each_memory_on_the_russian_grid_shows_its_own_russian_text(make_client):
    client_lang = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {"ru": OTHER_RUSSIAN}),
    ])
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_RUSSIAN.title, OTHER_RUSSIAN.description)]


def test_the_english_interface_shows_the_english_text_where_the_russian_one_shows_russian(
    client_lang,
):
    _set_language(client_lang, "en")
    english = client_lang.get("/organize?by=memories").text
    _set_language(client_lang, "ru")
    russian = client_lang.get("/organize?by=memories").text

    assert _cards(english) == [(TITLE, DESCRIPTION)]
    assert RUSSIAN.title not in Page(english).text
    assert _cards(russian) == [(RUSSIAN.title, RUSSIAN.description)]


def test_switching_the_interface_language_switches_the_grid_text(client_lang):
    assert client_lang.post("/settings/language", data={"language": "ru"}).status_code == 204
    russian = client_lang.get("/organize?by=memories").text
    assert client_lang.post("/settings/language", data={"language": "en"}).status_code == 204
    english = client_lang.get("/organize?by=memories").text

    assert _cards(russian) == [(RUSSIAN.title, RUSSIAN.description)]
    assert _cards(english) == [(TITLE, DESCRIPTION)]


def test_an_unknown_language_is_refused_and_the_grid_keeps_the_russian_text(client_lang):
    assert client_lang.post("/settings/language", data={"language": "ru"}).status_code == 204

    refused = client_lang.post("/settings/language", data={"language": "de"})
    body = client_lang.get("/organize?by=memories").text

    assert refused.status_code == 400
    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description)]


def test_a_memory_without_russian_text_shows_english_and_the_grid_calls_no_model(
    make_client, models, inference,
):
    client_lang = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {}),
    ])
    _set_language(client_lang, "ru")
    client_lang.app.state.await_voice_bake()
    models_before, inference_before = len(models.calls), len(inference.calls)

    body = client_lang.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_TITLE, OTHER_DESCRIPTION)]
    assert models.calls[models_before:] == []
    assert inference.calls[inference_before:] == []


def test_a_malformed_russian_text_shows_the_english_text(make_client):
    client_lang = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {}),
    ])
    conn = client_lang.app.state.context.conn
    conn.execute(
        "UPDATE groups SET params = ? WHERE kind = 'memory' AND name = ?",
        (json.dumps({"signature": "sig", "kind": "event",
                     "texts": {"ru": {"title": 5, "description": "x"}}}), OTHER_TITLE))
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_TITLE, OTHER_DESCRIPTION)]


def test_the_russian_interface_shows_the_russian_tribute_text(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=tributes").text

    assert _cards(body) == [(TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description)]
    assert TRIBUTE_TITLE not in Page(body).text
    assert TRIBUTE_STORY not in Page(body).text


def test_a_tribute_without_russian_text_shows_english_beside_a_russian_one(make_client):
    client_lang = make_client([], [
        _tribute(TRIBUTE_TITLE, TRIBUTE_STORY, 6, {"ru": TRIBUTE_RUSSIAN}),
        _tribute(OTHER_TRIBUTE_TITLE, OTHER_TRIBUTE_STORY, 7, {}),
    ])
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=tributes").text

    assert _cards(body) == [(TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description),
                            (OTHER_TRIBUTE_TITLE, OTHER_TRIBUTE_STORY)]


def test_a_photo_opened_from_a_memory_card_shows_the_russian_header(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/photo/2?ctx=album:memories::memory-0").text

    assert _header(body, RUSSIAN, MemoryText(TITLE, DESCRIPTION))


def test_a_photo_opened_from_a_tribute_card_shows_the_russian_header(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/photo/6?ctx=album:tributes::memory-1").text

    assert _header(body, TRIBUTE_RUSSIAN, MemoryText(TRIBUTE_TITLE, TRIBUTE_STORY))


def test_the_chat_memory_card_shows_the_russian_text(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/chat/stream", params={"q": "show me my memory in borjomi"}).text

    assert _streamed_cards(body) == [(RUSSIAN.title, RUSSIAN.description)]


def test_a_photo_opened_from_a_chat_memory_card_shows_the_russian_header(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/photo/2?ctx=chat-memory:memory-0").text

    assert _header(body, RUSSIAN, MemoryText(TITLE, DESCRIPTION))


def test_a_tribute_opened_from_chat_shows_the_russian_header(client_lang):
    _set_language(client_lang, "ru")

    body = client_lang.get("/photo/6?ctx=chat-memory:memory-1").text

    assert _header(body, TRIBUTE_RUSSIAN, MemoryText(TRIBUTE_TITLE, TRIBUTE_STORY))


def test_the_stage_two_plan_keeps_english_titles_and_folders_under_a_russian_interface(conn):
    add_photo(conn, photo_id=1, content_hash="aaaa1111", thumb_key="1.jpg", bytes=1,
              sources=["IMG_4471.jpg"])
    replace_memories(conn, OWNER_lang, [_memory(TITLE, DESCRIPTION, [1], {"ru": RUSSIAN})])
    set_setting(conn, OWNER_lang, LANGUAGE_KEY, "ru")
    organizer = MemoriesOrganizer()

    plan = build_plan(conn, OWNER_lang, organizer, generated_at=WHEN)
    shown = organizer.organize(conn, OWNER_lang, language="ru")

    assert [(a["folder"], a["title"], a["description"]) for a in plan["albums"]] == [
        (TITLE, TITLE, DESCRIPTION)]
    assert [f["target"] for f in plan["files"]] == [f"{TITLE}/IMG_4471.jpg"]
    assert [(a.title, a.description) for a in shown] == [(RUSSIAN.title, RUSSIAN.description)]


def test_html_characters_in_the_russian_text_show_as_plain_text(make_client):
    client_lang = make_client([_memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": UNSAFE_RUSSIAN})])
    _set_language(client_lang, "ru")

    body = client_lang.get("/organize?by=memories").text

    assert _cards(body) == [(UNSAFE_RUSSIAN.title, UNSAFE_RUSSIAN.description)]
    assert Page(body).find_all("гроза") == [] and Page(body).find_all("b") == []
