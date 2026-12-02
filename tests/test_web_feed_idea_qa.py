"""TECH-68 — the idea field of the Prepare and ↻ Regenerate forms on `/feed` (design §11.1,
§13): what it shows, what a post stores, the cap, the suggestions and their Russian
texts. The stored idea is read from the `memory_ideas` rows themselves."""

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from feed import saved_voices as sv
from feed.store import Presentation, read_presentation, save_presentation
from feed.voice import offered
from tests.factories import add_photo
from tests.i18n_qa.support import has_cyrillic, store_language
from tests.test_feed_build import edit_passage
from tests.test_web_feed import FakeModels
from web.app import create_app

KEY = "memory-0"
DESCRIPTION = "Warm afternoon."
IDEA = "grandma's 80th birthday, make it funny, jazz piano"
OTHER_IDEA = "a quiet walk, slow strings"
UNSAFE_IDEA = 'She said "hi" & <b>left</b> </textarea><script>x()</script>'
MESSY_IDEA = "  grandma's   80th\n\tbirthday,  make it\r\nfunny  "
NORMALISED_IDEA = "grandma's 80th birthday, make it funny"
DRAFT_LINE = ("Your edited narration is spoken as written: the idea changes none of its "
              "words.")
TOO_LONG = ("The idea is longer than this app allows: 1001 characters, at most 1000.")
RU_CATALOG = Path(__file__).resolve().parent.parent / "i18n" / "ru.json"


class FeedForms(HTMLParser):
    """Every field named `idea` and every button with `data-idea`, each with the form
    it sits in (None outside any form)."""

    def __init__(self) -> None:
        super().__init__()
        self.forms: list[dict[str, str]] = []
        self.form: int | None = None
        self.fields: list[tuple[int | None, str, str]] = []
        self.buttons: list[tuple[int | None, dict[str, str]]] = []
        self.text_area: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        attributes = {name: value or "" for name, value in attrs}
        if tag == "form":
            self.forms.append(attributes)
            self.form = len(self.forms) - 1
        elif tag == "textarea" and attributes.get("name") == "idea":
            self.text_area = []
        elif tag == "input" and attributes.get("name") == "idea":
            self.fields.append((self.form, "input", attributes.get("value", "")))
        elif tag == "button" and "data-idea" in attributes:
            self.buttons.append((self.form, attributes))

    def handle_endtag(self, tag):
        if tag == "form":
            self.form = None
        elif tag == "textarea" and self.text_area is not None:
            self.fields.append((self.form, "textarea", "".join(self.text_area)))
            self.text_area = None

    def handle_data(self, data):
        if self.text_area is not None:
            self.text_area.append(data)

    def prepare_forms(self) -> list[int]:
        return [n for n, form in enumerate(self.forms)
                if form.get("method") == "post" and form.get("action") == f"/feed/{KEY}/prepare"]

    def only_prepare_form(self) -> int:
        forms = self.prepare_forms()
        assert len(forms) == 1, f"the page has {len(forms)} prepare forms"
        return forms[0]

    def fields_in(self, form: int) -> list[str]:
        return [value for at, _, value in self.fields if at == form]

    def ideas_in(self, form: int) -> list[str]:
        return [attributes["data-idea"] for at, attributes in self.buttons if at == form]


def forms_of(body: str) -> FeedForms:
    parsed = FeedForms()
    parsed.feed(body)
    parsed.close()
    return parsed


def form_html(body: str, regen: bool) -> str:
    opening = 'class="feed-regen"' if regen else f'<form method="post" action="/feed/{KEY}/prepare">'
    start = body.find(opening)
    assert start != -1, f"the page has no {opening}"
    return body[start:body.index("</form>", start)]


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
    replace_memories(conn, settings.owner_id,
                     [Memory("Beach day", DESCRIPTION, [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


def conn_of(client):
    return client.app.state.context.conn


def group_of(client) -> int:
    return int(conn_of(client).execute(
        "SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])


def stored(client) -> str | None:
    row = conn_of(client).execute("SELECT text FROM memory_ideas WHERE group_id = ?",
                                  (group_of(client),)).fetchone()
    return None if row is None else row["text"]


def store_idea(client, text: str) -> None:
    conn_of(client).execute(
        "INSERT INTO memory_ideas(group_id, text, updated_at) VALUES (?, ?, ?)",
        (group_of(client), text, "2026-12-02T10:00:00Z"))


def ready_film(client, idea: object = None, language: str = "en") -> None:
    save_presentation(conn_of(client), Presentation(
        group_id=group_of(client), language=language, signature="sig", timeline={},
        music_key=None, narration_key="n.wav", status="ready", error=None,
        decisions={"story": {"idea": idea}}))


def prepare(client, data: dict[str, str]):
    response = client.post(f"/feed/{KEY}/prepare", data=data, follow_redirects=False)
    client.app.state.await_feed_build()
    return response


def no_build_started(client) -> bool:
    return (client.app.state.feed_build_thread is None
            and client.app.state.feed_building is None
            and client.app.state.feed_queued is None)


# --- AC1: one idea field on each form, holding the stored idea -------------------------


def test_the_prepare_form_has_one_empty_idea_field(client):
    page = forms_of(client.get(f"/feed/{KEY}").text)
    form = page.only_prepare_form()
    assert page.fields_in(form) == [""]
    assert len(page.fields) == 1


def test_the_regenerate_form_holds_the_stored_idea(client):
    store_idea(client, IDEA)
    ready_film(client)
    body = client.get(f"/feed/{KEY}").text
    page = forms_of(body)
    form = page.only_prepare_form()
    assert page.forms[form].get("class") == "feed-regen"
    assert page.fields_in(form) == [IDEA]
    assert len(page.fields) == 1


def test_a_stored_idea_with_markup_is_shown_as_written(client):
    store_idea(client, UNSAFE_IDEA)
    body = client.get(f"/feed/{KEY}").text
    page = forms_of(body)
    form = page.only_prepare_form()
    assert page.fields_in(form) == [UNSAFE_IDEA]
    assert "<script>x()</script>" not in body


# --- AC2: a post stores the idea before the build starts -------------------------------


def test_a_prepare_post_stores_the_idea_normalised(client):
    response = prepare(client, {"lang": "en", "idea": MESSY_IDEA})
    assert response.status_code == 303
    assert stored(client) == NORMALISED_IDEA


def test_the_film_started_by_the_post_reads_the_posted_idea(client):
    prepare(client, {"lang": "en", "idea": IDEA})
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert film is not None and film.status == "ready"
    assert film.decisions["story"].get("idea") == IDEA


def test_a_regenerate_post_with_an_empty_idea_removes_the_stored_one(client):
    prepare(client, {"lang": "en", "idea": IDEA})
    assert stored(client) == IDEA
    prepare(client, {"lang": "en", "idea": ""})
    assert stored(client) is None
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert "idea" in film.decisions["story"]
    assert film.decisions["story"]["idea"] is None


def test_a_reload_shows_the_posted_idea_in_the_field(client):
    prepare(client, {"lang": "en", "idea": IDEA})
    page = forms_of(client.get(f"/feed/{KEY}").text)
    form = page.only_prepare_form()
    assert page.fields_in(form) == [IDEA]


# --- AC3: over 1000 characters is refused with 422 and stores nothing ------------------


def test_an_idea_over_the_cap_is_422_and_stores_no_idea_no_narrator_and_no_build(client):
    narrator = f"preset:{offered('en')[0].name}"
    response = client.post(f"/feed/{KEY}/prepare",
                           data={"lang": "en", "narrator": narrator, "idea": "a" * 1001},
                           follow_redirects=False)
    client.app.state.await_feed_build()
    assert response.status_code == 422
    assert response.json()["detail"] == TOO_LONG
    assert stored(client) is None
    assert sv.read_narrator(conn_of(client), group_of(client), "en") is None
    assert no_build_started(client)


def test_an_idea_of_exactly_the_cap_is_accepted(client):
    longest = "a" * 1000
    response = prepare(client, {"lang": "en", "idea": longest})
    assert response.status_code == 303
    assert stored(client) == longest


def test_a_refused_idea_keeps_the_stored_one(client):
    prepare(client, {"lang": "en", "idea": IDEA})
    response = prepare(client, {"lang": "en", "idea": "b" * 1001})
    assert response.status_code == 422
    assert stored(client) == IDEA


# --- AC8: with a draft, both forms say the idea changes none of its words ---------------


def test_with_a_draft_the_regenerate_form_says_the_idea_keeps_its_words(client):
    prepare(client, {"lang": "en"})
    edit_passage(conn_of(client), group_of(client), 1, "The light was silver.")
    body = client.get(f"/feed/{KEY}").text
    assert DRAFT_LINE in form_html(body, regen=True)


def test_with_a_draft_the_prepare_form_says_the_idea_keeps_its_words(client):
    prepare(client, {"lang": "en"})
    edit_passage(conn_of(client), group_of(client), 1, "The light was silver.")
    conn_of(client).execute("DELETE FROM memory_presentations WHERE group_id = ?",
                            (group_of(client),))
    body = client.get(f"/feed/{KEY}").text
    assert DRAFT_LINE in form_html(body, regen=False)


# --- AC9: buttons that fill the field -----------------------------------------------------


def test_the_buttons_offer_the_used_ideas_and_the_memorys_plot(client):
    ready_film(client, IDEA, "en")
    ready_film(client, OTHER_IDEA, "ru")
    page = forms_of(client.get(f"/feed/{KEY}").text)
    form = page.only_prepare_form()
    assert sorted(page.ideas_in(form)) == sorted([IDEA, OTHER_IDEA, DESCRIPTION])
    assert all(attributes.get("type") == "button"
               for at, attributes in page.buttons if at == form)


def test_the_fields_own_value_is_not_offered_again(client):
    store_idea(client, IDEA)
    ready_film(client, IDEA, "en")
    page = forms_of(client.get(f"/feed/{KEY}").text)
    form = page.only_prepare_form()
    assert page.ideas_in(form) == [DESCRIPTION]


def test_a_suggestion_with_markup_is_carried_as_written(client):
    ready_film(client, UNSAFE_IDEA, "en")
    body = client.get(f"/feed/{KEY}").text
    page = forms_of(body)
    form = page.only_prepare_form()
    assert UNSAFE_IDEA in page.ideas_in(form)
    assert "<script>x()</script>" not in body


# --- AC12: every new UI string has its Russian text --------------------------------------


def test_the_draft_line_has_a_russian_text():
    catalog = json.loads(RU_CATALOG.read_text(encoding="utf-8"))
    assert DRAFT_LINE in catalog
    assert has_cyrillic(catalog[DRAFT_LINE])


def test_the_cap_refusal_answers_in_russian(client):
    store_language(client, "ru")
    response = client.post(f"/feed/{KEY}/prepare", data={"lang": "en", "idea": "a" * 1001},
                           follow_redirects=False)
    client.app.state.await_feed_build()
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert has_cyrillic(detail)
    assert "1001" in detail and "1000" in detail
