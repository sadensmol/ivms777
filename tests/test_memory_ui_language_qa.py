"""TECH-70: the memory and tribute cards, the photo header opened from them and the chat
memory card show the memory text in the interface language, English as the fallback;
the stage-2 plan stays English (§11, §13.2)."""

import html
import json
import re
from collections.abc import Sequence
from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient

from albums.memories import MemoriesOrganizer
from albums.memory_store import Memory, MemoryText, add_tribute, replace_memories
from config import Settings
from db.settings import set_setting
from inference.fakes import FakeInferenceClient
from organize.plan import build_plan
from tests.factories import add_photo
from web.app import create_app

OWNER = 1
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
        replace_memories(conn, OWNER, list(memories))
        for tribute in tributes:
            add_tribute(conn, OWNER, tribute)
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
def client(make_client) -> TestClient:
    return make_client(
        [_memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN})],
        [_tribute(TRIBUTE_TITLE, TRIBUTE_STORY, 6, {"ru": TRIBUTE_RUSSIAN})],
    )


def _set_language(client: TestClient, language: str) -> None:
    set_setting(client.app.state.context.conn, OWNER, LANGUAGE_KEY, language)


def _cards(body: str) -> list[tuple[str, str]]:
    """Each card's title and description, as the viewer reads them."""
    found = re.findall(
        r'<section class="album">.*?<h2>(.*?)</h2>\s*<p class="album-desc">(.*?)</p>',
        body, re.DOTALL)
    return [(html.unescape(title.strip()), html.unescape(description.strip()))
            for title, description in found]


def _raw_card(body: str) -> tuple[str, str]:
    found = re.search(
        r'<section class="album">.*?<h2>(.*?)</h2>\s*<p class="album-desc">(.*?)</p>',
        body, re.DOTALL)
    assert found is not None, "the page has no card"
    return found.group(1), found.group(2)


def _header(body: str) -> tuple[str, str]:
    """The title and description of the collection a photo was opened within."""
    title = re.search(r'<div class="photo-collection">.*?<strong>(.*?)</strong>', body,
                      re.DOTALL)
    description = re.search(r'<p class="photo-collection-desc">(.*?)</p>', body, re.DOTALL)
    assert title is not None and description is not None, "the photo has no collection header"
    return html.unescape(title.group(1).strip()), html.unescape(description.group(1).strip())


def _streamed_cards(body: str) -> list[tuple[str, str]]:
    events = re.findall(r"event: memory\ndata: (.*)\n", body)
    assert events, "the chat answer carries no memory card"
    return [card for event in events for card in _cards(json.loads(event)["html"])]


# --- AC1: the Russian interface shows the Russian memory text -------------------------


def test_the_russian_interface_shows_the_russian_memory_text_on_the_grid(client):
    _set_language(client, "ru")

    body = client.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description)]
    assert TITLE not in body
    assert DESCRIPTION not in body


def test_each_memory_on_the_russian_grid_shows_its_own_russian_text(make_client):
    client = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {"ru": OTHER_RUSSIAN}),
    ])
    _set_language(client, "ru")

    body = client.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_RUSSIAN.title, OTHER_RUSSIAN.description)]


# --- AC2: the English interface shows the English text --------------------------------


def test_the_english_interface_shows_the_english_text_where_the_russian_one_shows_russian(
    client,
):
    _set_language(client, "en")
    english = client.get("/organize?by=memories").text
    _set_language(client, "ru")
    russian = client.get("/organize?by=memories").text

    assert _cards(english) == [(TITLE, DESCRIPTION)]
    assert RUSSIAN.title not in english
    assert _cards(russian) == [(RUSSIAN.title, RUSSIAN.description)]


# --- AC3: a language switch changes the grid on the next load -------------------------


def test_switching_the_interface_language_switches_the_grid_text(client):
    assert client.post("/settings/language", data={"language": "ru"}).status_code == 204
    russian = client.get("/organize?by=memories").text
    assert client.post("/settings/language", data={"language": "en"}).status_code == 204
    english = client.get("/organize?by=memories").text

    assert _cards(russian) == [(RUSSIAN.title, RUSSIAN.description)]
    assert _cards(english) == [(TITLE, DESCRIPTION)]


def test_an_unknown_language_is_refused_and_the_grid_keeps_the_russian_text(client):
    assert client.post("/settings/language", data={"language": "ru"}).status_code == 204

    refused = client.post("/settings/language", data={"language": "de"})
    body = client.get("/organize?by=memories").text

    assert refused.status_code == 400
    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description)]


# --- AC4: English fallback, no model call ---------------------------------------------


def test_a_memory_without_russian_text_shows_english_and_the_grid_calls_no_model(
    make_client, models, inference,
):
    client = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {}),
    ])
    _set_language(client, "ru")
    client.app.state.await_voice_bake()
    models_before, inference_before = len(models.calls), len(inference.calls)

    body = client.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_TITLE, OTHER_DESCRIPTION)]
    assert models.calls[models_before:] == []
    assert inference.calls[inference_before:] == []


def test_a_malformed_russian_text_shows_the_english_text(make_client):
    client = make_client([
        _memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": RUSSIAN}),
        _memory(OTHER_TITLE, OTHER_DESCRIPTION, SECOND_PHOTOS, {}),
    ])
    conn = client.app.state.context.conn
    conn.execute(
        "UPDATE groups SET params = ? WHERE kind = 'memory' AND name = ?",
        (json.dumps({"signature": "sig", "kind": "event",
                     "texts": {"ru": {"title": 5, "description": "x"}}}), OTHER_TITLE))
    _set_language(client, "ru")

    body = client.get("/organize?by=memories").text

    assert _cards(body) == [(RUSSIAN.title, RUSSIAN.description),
                            (OTHER_TITLE, OTHER_DESCRIPTION)]


# --- AC5: the Russian tributes grid ---------------------------------------------------


def test_the_russian_interface_shows_the_russian_tribute_text(client):
    _set_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    assert _cards(body) == [(TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description)]
    assert TRIBUTE_TITLE not in body
    assert TRIBUTE_STORY not in body


def test_a_tribute_without_russian_text_shows_english_beside_a_russian_one(make_client):
    client = make_client([], [
        _tribute(TRIBUTE_TITLE, TRIBUTE_STORY, 6, {"ru": TRIBUTE_RUSSIAN}),
        _tribute(OTHER_TRIBUTE_TITLE, OTHER_TRIBUTE_STORY, 7, {}),
    ])
    _set_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    assert _cards(body) == [(TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description),
                            (OTHER_TRIBUTE_TITLE, OTHER_TRIBUTE_STORY)]


# --- AC6: the photo header opened from a memory or tribute card -----------------------


def test_a_photo_opened_from_a_memory_card_shows_the_russian_header(client):
    _set_language(client, "ru")

    body = client.get("/photo/2?ctx=album:memories::memory-0").text

    assert _header(body) == (RUSSIAN.title, RUSSIAN.description)


def test_a_photo_opened_from_a_tribute_card_shows_the_russian_header(client):
    _set_language(client, "ru")

    body = client.get("/photo/6?ctx=album:tributes::memory-1").text

    assert _header(body) == (TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description)


# --- AC7: the chat memory card and the photo opened from it ---------------------------


def test_the_chat_memory_card_shows_the_russian_text(client):
    _set_language(client, "ru")

    body = client.get("/chat/stream", params={"q": "show me my memory in borjomi"}).text

    assert _streamed_cards(body) == [(RUSSIAN.title, RUSSIAN.description)]


def test_a_photo_opened_from_a_chat_memory_card_shows_the_russian_header(client):
    _set_language(client, "ru")

    body = client.get("/photo/2?ctx=chat-memory:memory-0").text

    assert _header(body) == (RUSSIAN.title, RUSSIAN.description)


def test_a_tribute_opened_from_chat_shows_the_russian_header(client):
    _set_language(client, "ru")

    body = client.get("/photo/6?ctx=chat-memory:memory-1").text

    assert _header(body) == (TRIBUTE_RUSSIAN.title, TRIBUTE_RUSSIAN.description)


# --- AC8: the stage-2 plan stays English ----------------------------------------------


def test_the_stage_two_plan_keeps_english_titles_and_folders_under_a_russian_interface(conn):
    add_photo(conn, photo_id=1, content_hash="aaaa1111", thumb_key="1.jpg", bytes=1,
              sources=["IMG_4471.jpg"])
    replace_memories(conn, OWNER, [_memory(TITLE, DESCRIPTION, [1], {"ru": RUSSIAN})])
    set_setting(conn, OWNER, LANGUAGE_KEY, "ru")
    organizer = MemoriesOrganizer()

    plan = build_plan(conn, OWNER, organizer, generated_at=WHEN)
    shown = organizer.organize(conn, OWNER, language="ru")

    assert [(a["folder"], a["title"], a["description"]) for a in plan["albums"]] == [
        (TITLE, TITLE, DESCRIPTION)]
    assert [f["target"] for f in plan["files"]] == [f"{TITLE}/IMG_4471.jpg"]
    assert [(a.title, a.description) for a in shown] == [(RUSSIAN.title, RUSSIAN.description)]


# --- AC10: HTML characters in the Russian text are plain text -------------------------


def test_html_characters_in_the_russian_title_show_as_plain_text(make_client):
    client = make_client([_memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": UNSAFE_RUSSIAN})])
    _set_language(client, "ru")

    body = client.get("/organize?by=memories").text

    raw_title, _ = _raw_card(body)
    assert "<гроза>" not in body
    assert html.unescape(raw_title.strip()) == UNSAFE_RUSSIAN.title


def test_html_characters_in_the_russian_description_show_as_plain_text(make_client):
    client = make_client([_memory(TITLE, DESCRIPTION, FIRST_PHOTOS, {"ru": UNSAFE_RUSSIAN})])
    _set_language(client, "ru")

    body = client.get("/organize?by=memories").text

    _, raw_description = _raw_card(body)
    assert "<b>ливень</b>" not in body
    assert html.unescape(raw_description.strip()) == UNSAFE_RUSSIAN.description
