"""TECH-69 AC1, AC4, AC6, AC7: Prepare or Regenerate of a Russian film writes the
memory's Russian title and description first, as a named stage, and the film page shows
them (§11, §11.1, §13.2)."""

import json
import re
import threading
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from config import Settings
from db.settings import set_setting
from feed.store import Presentation, read_presentation, save_presentation
from tests.factories import add_photo
from tests.test_web_feed import FakeModels
from web.app import create_app

OWNER = 1
TITLE = "A rainy day in the woods"
DESCRIPTION = "We were out in the woods, and it was raining pretty hard."
RUSSIAN = MemoryText(title="Дождливый день в лесу",
                     description="Мы были в лесу, и шёл сильный дождь.")
RUSSIAN_STORY_START = "Тёплый день у воды"
CALL_WAIT_SECONDS = 5.0
RELEASE_WAIT_SECONDS = 10.0


class FilmModels(FakeModels):
    """The models service of the film job. The call that carries the memory's English
    title and description as its JSON answers `title_reply` (a reply, or an exception to
    raise); every other call is the film build's own, answered as `FakeModels` does.
    `during_title_call` runs inside that call, while the job waits on the model."""

    def __init__(self, title_reply: object,
                 during_title_call: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.title_reply = title_reply
        self.during_title_call = during_title_call
        self.title_calls = 0
        self.spoken: list[tuple[str, str]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        if _carries_the_english_memory_text(messages):
            self.title_calls += 1
            if self.during_title_call is not None:
                self.during_title_call()
            if isinstance(self.title_reply, Exception):
                raise self.title_reply
            return str(self.title_reply)
        return super().text_complete(model, messages, json_schema=json_schema, **kw)

    def speak(self, text, language="en", *args, **kwargs):
        self.spoken.append((text, language))
        return super().speak(text, language, *args, **kwargs)


def _carries_the_english_memory_text(messages) -> bool:
    try:
        sent = json.loads(str(messages[-1].get("content", "")))
    except ValueError:
        return False
    return (isinstance(sent, dict) and sent.get("title") == TITLE
            and sent.get("description") == DESCRIPTION)


def _russian_reply() -> str:
    return json.dumps({"title": RUSSIAN.title, "description": RUSSIAN.description},
                      ensure_ascii=False)


def _app(settings, monkeypatch, models: FilmModels):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: models)
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER, [Memory(TITLE, DESCRIPTION, [1, 2, 3], "sig")])
    return app


def _conn(client):
    return client.app.state.context.conn


def _group_id(client) -> int:
    return int(_conn(client).execute(
        "SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])


def _prepare_russian(client) -> None:
    client.post("/feed/memory-0/prepare", data={"lang": "ru"}, follow_redirects=False)
    client.app.state.await_feed_build()


def _title_card(body: str) -> tuple[str, str]:
    title = re.search(r'<span class="feed-start-title">(.*?)</span>', body, re.DOTALL)
    description = re.search(r'<span class="feed-start-desc">(.*?)</span>', body, re.DOTALL)
    assert title is not None and description is not None, "the page has no title card"
    return title.group(1), description.group(1)


def _step_line(fragment: str) -> str:
    found = re.search(r'<p class="feed-step">(.*?)</p>', fragment, re.DOTALL)
    assert found is not None, f"the progress fragment has no step line: {fragment!r}"
    return found.group(1)


# --- AC1: the Russian film page shows the Russian title after Prepare or Regenerate ----


def test_a_russian_prepare_writes_the_russian_title_the_page_then_shows(settings, monkeypatch):
    models = FilmModels(_russian_reply())
    with TestClient(_app(settings, monkeypatch, models)) as client:
        _prepare_russian(client)

        body = client.get("/feed/memory-0?lang=ru").text

        assert _title_card(body) == (RUSSIAN.title, RUSSIAN.description)
        assert memory_text(_conn(client), _group_id(client), "ru") == RUSSIAN
        assert models.title_calls == 1


def test_a_russian_regenerate_of_a_ready_english_titled_film_shows_the_russian_title(
    settings, monkeypatch,
):
    models = FilmModels(_russian_reply())
    with TestClient(_app(settings, monkeypatch, models)) as client:
        save_presentation(_conn(client), Presentation(
            group_id=_group_id(client), language="ru", signature="sig", timeline={},
            music_key=None, narration_key="n.wav", status="ready", error=None, decisions={}))
        assert _title_card(client.get("/feed/memory-0?lang=ru").text) == (TITLE, DESCRIPTION)

        _prepare_russian(client)

        body = client.get("/feed/memory-0?lang=ru").text
        assert _title_card(body) == (RUSSIAN.title, RUSSIAN.description)
        assert models.title_calls == 1


# --- AC4: a failed text call still makes the film, with the English title ---------------


def test_a_failed_title_call_still_makes_the_russian_film_with_the_english_title(
    settings, monkeypatch,
):
    models = FilmModels(RuntimeError("500 Internal Server Error"))
    with TestClient(_app(settings, monkeypatch, models)) as client:
        _prepare_russian(client)

        film = read_presentation(_conn(client), _group_id(client), "ru")
        body = client.get("/feed/memory-0?lang=ru").text

        assert models.title_calls == 1
        assert film is not None and film.status == "ready"
        assert _title_card(body) == (TITLE, DESCRIPTION)
        assert memory_text(_conn(client), _group_id(client), "ru") == MemoryText(
            TITLE, DESCRIPTION)


# --- AC6: the progress line names the stage while the text call runs -------------------


@pytest.mark.parametrize(("ui", "stage"), [
    pytest.param("ru", "пишем название", id="ru"),
    pytest.param("en", "writing the title", id="en"),
])
def test_the_progress_line_names_the_title_stage_while_the_call_runs(
    settings, monkeypatch, ui, stage,
):
    entered = threading.Event()
    release = threading.Event()

    def hold_the_call() -> None:
        entered.set()
        release.wait(timeout=RELEASE_WAIT_SECONDS)

    models = FilmModels(_russian_reply(), during_title_call=hold_the_call)
    with TestClient(_app(settings, monkeypatch, models)) as client:
        set_setting(_conn(client), OWNER, "ui_language", ui)
        client.post("/feed/memory-0/prepare", data={"lang": "ru"}, follow_redirects=False)
        try:
            assert entered.wait(timeout=CALL_WAIT_SECONDS), (
                "the Russian film job made no call for the memory's title")
            fragment = client.get("/feed/memory-0/prepare/progress?lang=ru").text
        finally:
            release.set()
            client.app.state.await_feed_build()

    assert _step_line(fragment).startswith(f"{stage} · ")


# --- AC7: the narration stays Russian once the Russian title is written ----------------


def test_the_narration_stays_russian_after_the_russian_title_is_written(
    settings, monkeypatch,
):
    models = FilmModels(_russian_reply())
    with TestClient(_app(settings, monkeypatch, models)) as client:
        _prepare_russian(client)

        film = read_presentation(_conn(client), _group_id(client), "ru")

        assert memory_text(_conn(client), _group_id(client), "ru") == RUSSIAN
        assert models.spoken, "the Russian film spoke nothing"
        assert all(language == "ru" for _, language in models.spoken)
        assert models.spoken[0][0].startswith(RUSSIAN_STORY_START)
        assert film is not None
        assert film.timeline["narration"].startswith(RUSSIAN_STORY_START)
