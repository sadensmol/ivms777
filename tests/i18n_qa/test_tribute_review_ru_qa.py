"""TECH-89 AC12: with Russian chosen, the tribute picker, the review page and the
suggestion fragments show no new English text (design §13.2)."""

import html
import re

from tests.i18n_qa.support import has_cyrillic, main, store_language, visible_text
from tests.test_tribute_qa import ANNA, add_person_photos
from tests.test_tribute_review_qa import STORIES, StoryModel, stories

REVIEW_URL = "/organize/tributes/new"
SUGGEST_URL = "/organize/tributes/suggest"
SUGGEST_PROGRESS_URL = "/organize/tributes/suggest/progress"
WAIT_SECONDS = 10.0
ENGLISH = ("Review photos", "Create tribute", "Suggest stories", "Suggest again",
           "Suggesting stories", "No story ideas could be written", "chosen", "at most",
           "Cancel")


def _english_left(text: str) -> list[str]:
    return [phrase for phrase in ENGLISH if phrase.casefold() in text.casefold()]


def _text(body: str) -> str:
    return html.unescape(visible_text(body))


def _suggest(client, person_id: int, photo_ids: list[int]):
    return client.post(SUGGEST_URL, data={"person_id": str(person_id),
                                          "photo_ids": [str(pid) for pid in photo_ids]})


def test_the_tribute_picker_reads_in_russian(client):
    add_person_photos(client.app.state.context.conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    picker = re.search(rf'<form\b[^>]*\baction="{REVIEW_URL}"[^>]*>(.*?)</form>', body, re.DOTALL)
    assert picker is not None, "the picker is no form to the review page"
    button = re.search(r"<button\b[^>]*>(.*?)</button>", picker.group(1), re.DOTALL)
    assert button is not None and has_cyrillic(button.group(1))
    assert _english_left(_text(picker.group(0))) == []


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
