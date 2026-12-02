"""TECH-66 AC13–AC17: the stage lines of the voice test, the voice hearing panel and the
rephrase job are shown in the UI language (design §13.2 "progress lines")."""

import json
import string
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i18n
from albums.memory_store import Memory, replace_memories
from config import Settings
from db.settings import set_setting
from feed.saved_voices import create_voice
from feed.voice_hearing import hear_takes
from feed.voice_preview import PreviewJob, PreviewText
from tests.factories import add_photo
from tests.test_voice_hearing import FakeASR, a_take
from tests.test_voice_preview import HookedStorage
from tests.test_web_feed import FakeModels
from web.app import create_app

OWNER = 1
RU_CATALOG = Path(__file__).resolve().parent.parent / "i18n" / "ru.json"
REPHRASE_JOB = "a" * 32
SENTENCE = "The water was warm."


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
    with TestClient(app) as test_client:
        yield test_client


def _ui(client, language: str) -> None:
    set_setting(client.app.state.context.conn, OWNER, "ui_language", language)


def _between(body: str, start_marker: str, end_marker: str = "</p>") -> str:
    assert start_marker in body, body
    start = body.index(start_marker) + len(start_marker)
    return body[start:body.index(end_marker, start)]


def _voice_test_step(client, stage: str, fraction: float) -> str:
    voice = create_voice(client.app.state.context.conn, OWNER, "Mum")
    previews = client.app.state.voice_previews
    job = PreviewJob(voice.id, "ru", PreviewText("custom", None, None, SENTENCE), "rev")
    with previews.lock:
        previews.run += 1
        previews.state = {"state": "running", "run": previews.run, "job": job,
                          "stage": stage, "fraction": fraction}
    return _between(client.get("/voices/preview").text, '<p class="preview-step">')


def _hearing_step(client, stage: str, fraction: float) -> str:
    voice = create_voice(client.app.state.context.conn, OWNER, "Mum")
    hearings = client.app.state.voice_hearings
    with hearings.lock:
        hearings.current = {"voice_id": voice.id, "pass": 1, "stage": stage,
                            "fraction": fraction}
    return _between(client.get(f"/voices/hearing?voice={voice.id}").text,
                    '<p class="hearing-step">')


def _rephrase_state(client, stage: str, fraction: float, film_language: str) -> dict:
    jobs = client.app.state.rephrases
    with jobs.lock:
        jobs.state = {"job": REPHRASE_JOB, "key": "memory-0", "language": film_language,
                      "state": "running", "stage": stage, "fraction": fraction}
    response = client.get(f"/feed/memory-0/narration/rephrase/{REPHRASE_JOB}")
    assert response.status_code == 200
    return response.json()


def _hearing_labels(conn, tmp_path) -> list[str]:
    voices = HookedStorage(tmp_path / "voices")
    voice = create_voice(conn, OWNER, "Mum")
    a_take(conn, voices, voice.id, 220.0)
    a_take(conn, voices, voice.id, 330.0)
    labels: list[str] = []
    hear_takes(conn, FakeASR(), voices, OWNER, voice.id,
               progress=lambda stage, _fraction: labels.append(stage))
    return [label for label in labels if label.startswith("hearing the words")]


def _placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


# --- AC13: the voice test line --------------------------------------------------------


def test_a_russian_voice_test_line_is_all_russian(client):
    _ui(client, "ru")

    step = _voice_test_step(client, "generating the voice — about 12s left", 0.40)

    assert step == "создаём голос — осталось около 12 с · 40%"


def test_a_russian_voice_test_line_at_its_end_is_all_russian(client):
    _ui(client, "ru")

    step = _voice_test_step(client, "generating the voice — nearly there", 0.95)

    assert step == "создаём голос — почти готово · 95%"


# --- AC14: the voice hearing line -----------------------------------------------------


def test_a_russian_voice_hearing_line_is_all_russian(client):
    _ui(client, "ru")

    step = _hearing_step(client, "hearing the words · take 2 of 5", 0.20)

    assert step == "распознаём слова · дубль 2 из 5 · 20%"


def test_the_take_count_the_hearing_job_reports_reads_in_russian(conn, tmp_path):
    labels = _hearing_labels(conn, tmp_path)

    assert labels, "the hearing job reported no stage"
    assert i18n.job_stage_line("ru", labels[-1]) == "распознаём слова · дубль 2 из 2"


# --- AC15: the rephrase job state -----------------------------------------------------


def test_a_russian_rephrase_state_sends_the_russian_stage_line(client):
    _ui(client, "ru")

    state = _rephrase_state(client, "writing new words — about 40s left", 0.40, "en")

    assert state["stage"] == "пишем новые слова — осталось около 40 с"
    assert state["percent"] == 40


def test_a_russian_rephrase_state_at_its_end_is_all_russian(client):
    _ui(client, "ru")

    state = _rephrase_state(client, "writing new words — nearly there", 0.89, "en")

    assert state["stage"] == "пишем новые слова — почти готово"


def test_the_rephrase_panel_estimate_text_is_russian():
    estimate = i18n.translate("ru", "{stage} · {percent}% (estimate)",
                              stage=i18n.job_stage_line(
                                  "ru", "writing new words — about 40s left"),
                              percent=40)

    assert estimate == "пишем новые слова — осталось около 40 с · 40% (оценка)"


# --- AC16: the English lines are today's lines ---------------------------------------


@pytest.mark.parametrize("label", [
    pytest.param("generating the voice — about 12s left", id="voice-test"),
    pytest.param("hearing the words · take 2 of 5", id="voice-hearing"),
    pytest.param("writing new words — about 40s left", id="rephrase"),
])
def test_an_english_job_line_is_returned_unchanged(label):
    assert i18n.job_stage_line("en", label) == label


def test_the_hearing_job_still_reports_its_take_count_in_english(conn, tmp_path):
    labels = _hearing_labels(conn, tmp_path)

    assert labels == ["hearing the words · take 1 of 2", "hearing the words · take 2 of 2"]
    assert [i18n.job_stage_line("en", label) for label in labels] == labels


def test_an_english_rephrase_state_of_a_russian_film_stays_english(client):
    _ui(client, "en")

    state = _rephrase_state(client, "writing new words — about 40s left", 0.40, "ru")

    assert state["stage"] == "writing new words — about 40s left"
    assert i18n.job_stage_line("en", state["stage"]) == state["stage"]


# --- AC17: the new texts are in the server catalog -----------------------------------


@pytest.mark.parametrize(("context", "text"), [
    pytest.param("job stage", "writing new words", id="writing-new-words"),
    pytest.param(i18n.STEP_CONTEXT, i18n.TAKE_COUNT, id="take-count"),
])
def test_each_new_job_text_has_a_russian_entry_with_its_placeholders(context, text):
    catalog = json.loads(RU_CATALOG.read_text(encoding="utf-8"))
    key = f"{context}{i18n.CONTEXT_SEPARATOR}{text}"

    assert key in catalog, f"ru.json lacks {key!r}"
    assert isinstance(catalog[key], str) and catalog[key].strip()
    assert _placeholders(catalog[key]) == _placeholders(text)
