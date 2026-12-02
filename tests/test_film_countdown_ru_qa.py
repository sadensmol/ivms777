"""TECH-66 AC1–AC5: a film stage line with a countdown is shown in the UI language
(design §13.2 "progress lines"), and the English line stays as it is today."""

import json
import string
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i18n
from albums.memory_store import Memory, replace_memories
from config import Settings
from db.settings import set_setting
from feed.build import _Ticking
from tests.factories import add_photo
from tests.test_web_feed import FakeModels
from web.app import create_app

OWNER = 1
RU_CATALOG = Path(__file__).resolve().parent.parent / "i18n" / "ru.json"
PROGRESS = "/feed/memory-0/prepare/progress?lang=ru"
TICK_DEADLINE_S = 5.0


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    set_setting(conn, OWNER, "ui_language", "ru")
    with TestClient(app) as test_client:
        yield test_client


def _step(client, stage: str, fraction: float) -> str:
    client.app.state.feed_building = ("memory-0", "ru")
    client.app.state.feed_progress = {"stage": stage, "fraction": fraction}
    body = client.get(PROGRESS).text
    assert '<p class="feed-step">' in body, body
    start = body.index('<p class="feed-step">') + len('<p class="feed-step">')
    return body[start:body.index("</p>", start)]


def _placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


# --- AC1: a seconds countdown on the prepare fragment --------------------------------


def test_a_russian_seconds_countdown_is_all_russian_on_the_prepare_fragment(client):
    step = _step(client, "recording the voice — about 31s left", 0.52)

    assert step == "записываем голос — осталось около 31 с · 52%"


def test_a_two_digit_countdown_of_another_stage_is_russian(client):
    step = _step(client, "composing the music — about 45s left", 0.93)

    assert step == "сочиняем музыку — осталось около 45 с · 93%"


def test_a_countdown_after_an_unknown_stage_keeps_the_stage_escaped(client):
    step = _step(client, "<img src=x onerror=alert(1)> — about 31s left", 0.52)

    assert "<img" not in step
    assert step == "&lt;img src=x onerror=alert(1)&gt; — осталось около 31 с · 52%"


# --- AC2: the minutes form and the end form ------------------------------------------


@pytest.mark.parametrize(("label", "expected"), [
    pytest.param("composing the music — about 3 min left",
                 "сочиняем музыку — осталось около 3 мин", id="minutes"),
    pytest.param("composing the music — nearly there",
                 "сочиняем музыку — почти готово", id="end"),
    pytest.param("recording the voice — about 1 min left",
                 "записываем голос — осталось около 1 мин", id="one-minute"),
])
def test_the_minutes_and_end_forms_are_russian(label, expected):
    assert i18n.job_stage_line("ru", label) == expected


def test_a_plain_stage_without_a_suffix_is_russian():
    assert i18n.job_stage_line("ru", "recording the voice") == "записываем голос"


def test_an_unknown_countdown_after_a_known_stage_keeps_the_suffix_as_it_is():
    assert (i18n.job_stage_line("ru", "composing the music — about 3 hours left")
            == "сочиняем музыку — about 3 hours left")


# --- AC3: the English line is today's line -------------------------------------------


@pytest.mark.parametrize("label", [
    pytest.param("recording the voice — about 31s left", id="seconds"),
    pytest.param("composing the music — about 3 min left", id="minutes"),
    pytest.param("composing the music — nearly there", id="end"),
    pytest.param("recording the voice", id="plain"),
    pytest.param("a stage nobody knows — about soon", id="unknown"),
])
def test_an_english_stage_line_is_returned_unchanged(label):
    assert i18n.job_stage_line("en", label) == label


def test_the_film_build_still_reports_its_countdown_in_english_words():
    seen: list[str] = []
    ticked = threading.Event()

    def progress(stage: str, _fraction: float) -> None:
        seen.append(stage)
        ticked.set()

    with _Ticking(progress, "composing the music", (0.92, 0.97), expect=20.0):
        assert ticked.wait(TICK_DEADLINE_S), "the countdown never ticked"
    label = seen[0]

    assert label.startswith("composing the music — about ")
    assert label.endswith("s left")
    assert i18n.job_stage_line("en", label) == label
    seconds = label.removeprefix("composing the music — about ").removesuffix("s left")
    assert (i18n.job_stage_line("ru", label)
            == f"сочиняем музыку — осталось около {seconds} с")


# --- AC4: an unknown line is shown as it is and never raises -------------------------


@pytest.mark.parametrize("label", [
    pytest.param("baking bread", id="unknown-stage"),
    pytest.param("{seconds}s", id="braces"),
    pytest.param("warming up — {minutes}", id="braces-after-dash"),
    pytest.param("x · take two of five", id="take-without-numbers"),
    pytest.param("<b>odd</b>", id="markup"),
])
def test_an_unknown_russian_stage_line_comes_back_unchanged(label):
    assert i18n.job_stage_line("ru", label) == label


# --- AC5: the countdown texts are in the server catalog -----------------------------


@pytest.mark.parametrize("text", [
    pytest.param(i18n.COUNTDOWN_MINUTES, id="minutes"),
    pytest.param(i18n.COUNTDOWN_SECONDS, id="seconds"),
    pytest.param(i18n.COUNTDOWN_END, id="end"),
])
def test_each_countdown_text_has_a_russian_entry_with_its_placeholders(text):
    catalog = json.loads(RU_CATALOG.read_text(encoding="utf-8"))
    key = f"{i18n.COUNTDOWN_CONTEXT}{i18n.CONTEXT_SEPARATOR}{text}"

    assert key in catalog, f"ru.json lacks {key!r}"
    assert isinstance(catalog[key], str) and catalog[key].strip()
    assert _placeholders(catalog[key]) == _placeholders(text)
