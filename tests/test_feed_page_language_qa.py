"""TECH-66 AC9–AC11: the film page shows the memory's title and description in the
film's language; the chat memory index stays English (§13.2). TECH-70 AC9: the Organize
grid follows the interface language, and the English film page stays English."""

import re

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from config import Settings
from db.settings import set_setting
from feed.store import Presentation, save_presentation
from tests.factories import add_photo
from tests.test_web_feed import FakeModels
from web.app import create_app

OWNER = 1
TITLE = "A rainy day in the woods"
DESCRIPTION = "We were out in the woods, and it was raining pretty hard."
RUSSIAN = MemoryText(title="Дождливый день в лесу",
                     description="Мы были в лесу, и шёл сильный дождь.")
UNSAFE_RUSSIAN = MemoryText(title="Дождь & <гроза>", description="<b>ливень</b> \"в лесу\"")


def _app(settings, monkeypatch, texts: dict[str, MemoryText]):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER, [Memory(TITLE, DESCRIPTION, [1, 2, 3], "sig", texts=texts)])
    return app


@pytest.fixture
def client(settings, monkeypatch):
    with TestClient(_app(settings, monkeypatch, {"ru": RUSSIAN})) as test_client:
        yield test_client


@pytest.fixture
def unsafe_client(settings, monkeypatch):
    with TestClient(_app(settings, monkeypatch, {"ru": UNSAFE_RUSSIAN})) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def _group_id(client) -> int:
    return int(_conn(client).execute(
        "SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])


def _ready_film(client, language: str) -> None:
    save_presentation(_conn(client), Presentation(
        group_id=_group_id(client), language=language, signature="sig", timeline={},
        music_key=None, narration_key="n.wav", status="ready", error=None, decisions={}))


def _page_title(body: str) -> str:
    found = re.search(r"<title>(.*?)</title>", body, re.DOTALL)
    assert found is not None, "the page has no <title>"
    return found.group(1).strip()


def _prepare_screen(body: str) -> tuple[str, str]:
    found = re.search(r'<div class="feed-prepare">\s*<h1>(.*?)</h1>\s*<p>(.*?)</p>', body,
                      re.DOTALL)
    assert found is not None, "the page has no prepare screen"
    return found.group(1), found.group(2)


def _title_card(body: str) -> tuple[str, str]:
    title = re.search(r'<span class="feed-start-title">(.*?)</span>', body, re.DOTALL)
    description = re.search(r'<span class="feed-start-desc">(.*?)</span>', body, re.DOTALL)
    assert title is not None and description is not None, "the page has no title card"
    return title.group(1), description.group(1)


# --- AC9: the Russian film page shows the Russian text -------------------------------


def test_the_russian_film_page_and_prepare_screen_show_the_russian_text(client):
    body = client.get("/feed/memory-0?lang=ru").text

    assert _page_title(body) == f"{RUSSIAN.title} — ivms777"
    assert _prepare_screen(body) == (RUSSIAN.title, RUSSIAN.description)


def test_the_russian_film_title_card_shows_the_russian_text(client):
    _ready_film(client, "ru")

    body = client.get("/feed/memory-0?lang=ru").text

    assert _title_card(body) == (RUSSIAN.title, RUSSIAN.description)


def test_the_russian_text_on_the_film_page_is_escaped(unsafe_client):
    body = unsafe_client.get("/feed/memory-0?lang=ru").text

    assert "<гроза>" not in body
    assert "<b>ливень</b>" not in body
    title, description = _prepare_screen(body)
    assert title == "Дождь &amp; &lt;гроза&gt;"
    assert description.startswith("&lt;b&gt;ливень&lt;/b&gt;")


# --- AC10: English, and the English fallback -----------------------------------------


def test_the_english_text_is_read_for_english(client):
    assert memory_text(_conn(client), _group_id(client), "en") == MemoryText(TITLE, DESCRIPTION)


def test_a_memory_without_russian_text_reads_its_english_text_for_russian(
    settings, monkeypatch,
):
    with TestClient(_app(settings, monkeypatch, {})) as client:
        assert (memory_text(_conn(client), _group_id(client), "ru")
                == MemoryText(TITLE, DESCRIPTION))


def test_a_memory_stored_before_this_change_reads_its_english_text(client):
    _conn(client).execute("UPDATE groups SET params = NULL WHERE id = ?", (_group_id(client),))

    assert memory_text(_conn(client), _group_id(client), "ru") == MemoryText(TITLE, DESCRIPTION)


def test_an_unknown_language_reads_the_english_text(client):
    assert memory_text(_conn(client), _group_id(client), "de") == MemoryText(TITLE, DESCRIPTION)


# --- AC11: the chat index stays English; the grid follows the interface language -----


def test_the_organize_grid_is_russian_while_the_english_film_and_the_index_stay_english(
    client,
):
    set_setting(_conn(client), OWNER, "ui_language", "ru")

    grid = client.get("/organize?by=memories").text
    film = client.get("/feed/memory-0?lang=en").text
    index = _conn(client).execute(
        "SELECT name, description FROM memory_fts WHERE rowid = ?",
        (_group_id(client),)).fetchone()

    assert RUSSIAN.title in grid
    assert TITLE not in grid
    assert _page_title(film) == f"{TITLE} — ivms777"
    assert _prepare_screen(film) == (TITLE, DESCRIPTION)
    assert (index["name"], index["description"]) == (TITLE, DESCRIPTION)


def test_the_chat_memory_index_stays_english_while_the_russian_text_is_stored(client):
    group_id = _group_id(client)

    row = _conn(client).execute(
        "SELECT name, description FROM memory_fts WHERE rowid = ?", (group_id,)).fetchone()

    assert (row["name"], row["description"]) == (TITLE, DESCRIPTION)
    assert memory_text(_conn(client), group_id, "ru") == RUSSIAN
