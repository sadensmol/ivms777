import ast
import json
import re
import string
import subprocess
import threading
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i18n
from albums.by_date import ByDateOrganizer
from albums.memory_store import Memory, replace_memories
from config import Settings
from db.settings import get_setting, set_setting
from feed.build import _Ticking
from feed.language import get_language as get_film_language
from feed.language import set_language as set_film_language
from feed.saved_voices import create_voice
from feed.voice_hearing import hear_takes
from feed.voice_preview import PreviewJob, PreviewText
from inference.models_client import ModelsClient
from ingest.people import Relation, set_relation
from ingest.vocab import load_vocab
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from organize.plan import build_plan
from tests.factories import add_person, add_photo
from tests.pages import (
    OWNER,
    SETTING_KEY,
    Page,
    has_cyrillic,
    html_lang,
    main,
    store_language,
    visible_text,
)
from tests.test_voice_hearing import FakeASR, a_take
from tests.test_voice_preview import HookedStorage
from tests.test_web_feed import FakeModels
from web.app import create_app

NAV_LABELS = ("Upload", "Library", "Chat", "Organize", "People", "Voices")


def nav(body: str):
    found = Page(body).find_all("nav")
    assert found, "the page has no top panel"
    return found[0]


def nav_link_texts(body: str) -> list[str]:
    return [e.text for e in nav(body).descendants if e.tag == "a"]


@pytest.fixture
def fake_models(settings, monkeypatch) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile=settings.profile)))._transport
    service = ModelsClient("http://modelsvc", transport=transport)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    return service


@pytest.fixture
def client(settings, fake_models):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


CONTEXT_SEPARATOR = "\u0004"
MISSING_TEXT = "No catalog has this text: {value}"
PERSON_TAKEN = "A person named «{name}» already exists."
NAME = "Ann"
RUSSIAN_ONE = "фотография"
RUSSIAN_FEW = "фотографии"
RUSSIAN_MANY = "фотографий"


def _photo_plural() -> tuple[str, str | None, list[str]]:
    """The catalog's plural entry whose Russian singular is "фотография"."""
    for key, value in i18n.catalog("ru").items():
        if isinstance(value, str) or len(value) != 3 or RUSSIAN_ONE not in value[0]:
            continue
        context, _, english = key.rpartition(CONTEXT_SEPARATOR)
        return english, context or None, list(value)
    raise AssertionError("the Russian catalog has no plural entry for photos")


def _russian_photos(count: int) -> str:
    english, context, _ = _photo_plural()
    return i18n.translate_plural("ru", english, english, count, context=context)


class TestTranslate:
    """The lookup, the plurals and the refusal message of the UI language."""

    def test_english_returns_the_text_with_its_values_filled(self):
        assert i18n.translate("en", MISSING_TEXT, value=NAME) == f"No catalog has this text: {NAME}"

    def test_russian_returns_the_catalog_text(self):
        entries = {
            key: value
            for key, value in i18n.catalog("ru").items()
            if isinstance(value, str) and CONTEXT_SEPARATOR not in key and "{" not in key
        }
        assert entries, "the Russian catalog has no plain entry"

        for english, russian in entries.items():
            assert i18n.translate("ru", english) == russian

    def test_russian_falls_back_to_the_english_text_with_its_values_filled(self):
        assert i18n.translate("ru", MISSING_TEXT, value=NAME) == f"No catalog has this text: {NAME}"

    def test_the_english_catalog_is_empty(self):
        assert i18n.catalog("en") == {}
        assert i18n.translate("en", "Upload") == "Upload"

    def test_english_plural_uses_one_for_a_single_item_and_other_for_the_rest(self):
        assert i18n.translate_plural("en", "{count} photo", "{count} photos", 1) == "1 photo"
        assert i18n.translate_plural("en", "{count} photo", "{count} photos", 5) == "5 photos"
        assert i18n.translate_plural("en", "{count} photo", "{count} photos", 0) == "0 photos"

    @pytest.mark.parametrize(
        ("count", "word"),
        [
            (1, RUSSIAN_ONE),
            (2, RUSSIAN_FEW),
            (3, RUSSIAN_FEW),
            (4, RUSSIAN_FEW),
            (5, RUSSIAN_MANY),
            (25, RUSSIAN_MANY),
            (11, RUSSIAN_MANY),
            (12, RUSSIAN_MANY),
            (14, RUSSIAN_MANY),
            (21, RUSSIAN_ONE),
            (22, RUSSIAN_FEW),
            (0, RUSSIAN_MANY),
        ],
    )
    def test_russian_plural_picks_the_form_of_the_count(self, count, word):
        text = _russian_photos(count)
        assert str(count) in text, (count, text)
        assert re.search(rf"\b{word}\b", text), (count, text)

    def test_a_user_message_keeps_its_template_and_values_and_reads_as_english(self):
        message = i18n.UserMessage(PERSON_TAKEN, name=NAME)

        assert isinstance(message, ValueError)
        assert message.template == PERSON_TAKEN
        assert dict(message.params) == {"name": NAME}
        assert str(message) == f"A person named «{NAME}» already exists."


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "web" / "templates"
STATIC = ROOT / "web" / "static"
SKIPPED_DIRS = {"tests", ".venv", "__pycache__", "docs", "scripts"}
TAG_CONTEXT = "tag"
PLURAL_FORMS = 3
_MARKED_CALL = re.compile(
    r"(?<![\w$])(?P<fn>tn|t)\(\s*(?P<q>['\"])(?P<text>(?:\\.|(?!(?P=q)).)*)(?P=q)",
    re.DOTALL,
)
_CONTEXT_ARG = re.compile(r"context\s*[=:]\s*(['\"])(.*?)\1")


def _key(text: str, context: str | None) -> str:
    return f"{context}{CONTEXT_SEPARATOR}{text}" if context else text


def _unescape(text: str) -> str:
    return re.sub(r"\\(['\"\\])", r"\1", text)


def _marked_in_markup(source: str) -> Iterator[tuple[str, bool]]:
    """(catalog key, is plural) of each `t("…")` / `tn("…", …)` call with a literal text."""
    for match in _MARKED_CALL.finditer(source):
        rest = source[match.end() :]
        call_args = rest[: rest.find(")")] if ")" in rest else rest
        context = _CONTEXT_ARG.search(call_args)
        yield (
            _key(_unescape(match["text"]), context.group(2) if context else None),
            match["fn"] == "tn",
        )


def _python_sources() -> Iterator[Path]:
    for path in ROOT.rglob("*.py"):
        if not SKIPPED_DIRS & set(path.relative_to(ROOT).parts):
            yield path


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _base_names(node: ast.ClassDef) -> set[str]:
    return {
        base.id if isinstance(base, ast.Name) else base.attr
        for base in node.bases
        if isinstance(base, ast.Name | ast.Attribute)
    }


def _marked_in_python() -> list[tuple[str, bool, str]]:
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in _python_sources()}
    classes = [
        node for tree in trees.values() for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    ]
    messages = {"UserMessage"}
    grown = True
    while grown:
        found = {node.name for node in classes if _base_names(node) & messages}
        grown = not found <= messages
        messages |= found

    marked = []
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            position = {"translate": 1, "translate_plural": 1}.get(name)
            if name in messages:
                position = 0
            if position is None or len(node.args) <= position:
                continue
            text = node.args[position]
            if not (isinstance(text, ast.Constant) and isinstance(text.value, str)):
                continue
            context = next(
                (
                    kw.value.value
                    for kw in node.keywords
                    if kw.arg == "context" and isinstance(kw.value, ast.Constant)
                ),
                None,
            )
            where = f"{path.relative_to(ROOT)}:{node.lineno}"
            marked.append((_key(text.value, context), name == "translate_plural", where))
    return marked


def _marked_in_templates_and_scripts() -> list[tuple[str, bool, str]]:
    marked = []
    scripts = [path for path in STATIC.glob("*.js") if ".min." not in path.name]
    sources = [*TEMPLATES.glob("*.html"), *scripts]
    for path in sources:
        for key, plural in _marked_in_markup(path.read_text(encoding="utf-8")):
            marked.append((key, plural, str(path.relative_to(ROOT))))
    return marked


def _fields(text: str) -> set[str]:
    return {
        re.split(r"[.\[]", name)[0]
        for _, name, _, _ in string.Formatter().parse(text)
        if name is not None
    }


def _missing(marked: list[tuple[str, bool, str]]) -> list[str]:
    russian = i18n.catalog("ru")
    missing = []
    for key, plural, where in marked:
        value = russian.get(key)
        if value is None:
            missing.append(f"{where}: {key!r} has no Russian text")
        elif plural and (isinstance(value, str) or len(value) != PLURAL_FORMS):
            missing.append(f"{where}: {key!r} needs {PLURAL_FORMS} plural forms")
        elif not plural and not isinstance(value, str):
            missing.append(f"{where}: {key!r} needs one Russian text")
    return missing


class TestCatalog:
    """Every text the code marks for translation has a Russian translation, and each translation uses the same placeholders as its English text."""

    def test_every_text_marked_in_templates_and_scripts_has_a_russian_text(self):
        marked = _marked_in_templates_and_scripts()

        assert marked, "no template or script marks a text for translation"
        assert _missing(marked) == []

    def test_every_text_marked_in_python_has_a_russian_text(self):
        marked = _marked_in_python()

        assert marked, "no Python code marks a text for translation"
        assert _missing(marked) == []

    def test_every_tag_label_has_a_russian_text(self):
        vocab = load_vocab(ROOT / "vocab.yaml")
        russian = i18n.catalog("ru")

        missing = [
            label
            for labels in vocab.dimensions.values()
            for label in labels
            if not isinstance(russian.get(_key(label, TAG_CONTEXT)), str)
        ]

        assert missing == []

    def test_every_translation_uses_the_placeholders_of_its_english_text(self):
        russian = i18n.catalog("ru")
        assert russian, "the Russian catalog is empty"

        wrong = []
        for key, value in russian.items():
            english = key.rpartition(CONTEXT_SEPARATOR)[2]
            try:
                expected = _fields(english)
                forms = [value] if isinstance(value, str) else list(value)
                for form in forms:
                    got = _fields(form)
                    if isinstance(value, str):
                        matches = got == expected
                    else:
                        matches = expected - {"count"} <= got <= expected | {"count"}
                    if not matches:
                        wrong.append(f"{key!r} -> {form!r}")
            except ValueError as error:
                wrong.append(f"{key!r}: malformed placeholder ({error})")

        assert wrong == []


OTHER_OWNER = 2
UNKNOWN_LANGUAGE = "de"


class TestLanguageSetting:
    """The UI language is an owner setting with an English default."""

    def test_with_no_stored_choice_the_language_is_english(self, conn):
        assert i18n.get_ui_language(conn, OWNER) == "en"

    def test_a_stored_russian_choice_is_read_back(self, conn):
        i18n.set_ui_language(conn, OWNER, "ru")

        assert i18n.get_ui_language(conn, OWNER) == "ru"
        assert get_setting(conn, OWNER, SETTING_KEY) == "ru"

    def test_the_choice_belongs_to_one_owner(self, conn):
        i18n.set_ui_language(conn, OWNER, "ru")

        assert i18n.get_ui_language(conn, OWNER) == "ru"
        assert i18n.get_ui_language(conn, OTHER_OWNER) == "en"

    def test_an_unknown_stored_value_reads_as_english(self, conn):
        set_setting(conn, OWNER, SETTING_KEY, UNKNOWN_LANGUAGE)

        assert i18n.get_ui_language(conn, OWNER) == "en"

    def test_setting_an_unknown_language_is_refused_and_keeps_the_choice(self, conn):
        i18n.set_ui_language(conn, OWNER, "ru")

        try:
            i18n.set_ui_language(conn, OWNER, UNKNOWN_LANGUAGE)
        except ValueError:
            refused = True
        else:
            refused = False

        assert refused, "an unknown language must raise ValueError"
        assert get_setting(conn, OWNER, SETTING_KEY) == "ru"


HISTORY_HEADERS = ("HX-Push-Url", "HX-Replace-Url", "HX-Redirect", "HX-Location")


def _choose(client, language: str):
    return client.post("/settings/language", data={"language": language})


def _conn(client):
    return client.app.state.context.conn


class TestLanguageRoute:
    """`POST /settings/language`: the page reloads in place, the choice is stored or refused, and it is independent of the film language."""

    def test_choosing_russian_reloads_the_same_page_without_a_history_entry(self, client):
        response = _choose(client, "ru")

        assert response.status_code == 204
        assert response.headers.get("HX-Refresh") == "true"
        for header in HISTORY_HEADERS:
            assert header not in response.headers, header

    def test_choosing_english_after_russian_reloads_again(self, client):
        _choose(client, "ru")

        response = _choose(client, "en")

        assert response.status_code == 204
        assert response.headers.get("HX-Refresh") == "true"
        assert i18n.get_ui_language(_conn(client), OWNER) == "en"

    def test_an_unknown_language_from_the_switch_is_refused_without_a_reload(self, client):
        response = _choose(client, UNKNOWN_LANGUAGE)

        assert response.status_code == 400
        assert "HX-Refresh" not in response.headers

    def test_the_chosen_language_is_stored_for_the_owner(self, client):
        _choose(client, "ru")

        assert get_setting(_conn(client), OWNER, SETTING_KEY) == "ru"
        assert html_lang(client.get("/library").text) == "ru"

    def test_the_chosen_language_survives_a_restart(self, settings, fake_models):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as first:
            assert _choose(first, "ru").status_code == 204

        with TestClient(create_app(settings)) as restarted:
            assert html_lang(restarted.get("/upload").text) == "ru"

    def test_an_unknown_language_is_a_400_and_changes_nothing(self, client):
        _choose(client, "ru")

        response = _choose(client, UNKNOWN_LANGUAGE)

        assert response.status_code == 400
        assert get_setting(_conn(client), OWNER, SETTING_KEY) == "ru"

    def test_an_unknown_stored_value_renders_english(self, client):
        set_setting(_conn(client), OWNER, SETTING_KEY, UNKNOWN_LANGUAGE)

        body = client.get("/library").text

        assert html_lang(body) == "en"
        assert Page(body).find_all("button", aria_label="Settings")

    def test_choosing_the_ui_language_leaves_the_film_language_alone(self, client):
        _choose(client, "ru")

        assert i18n.get_ui_language(_conn(client), OWNER) == "ru"
        assert get_film_language(_conn(client), OWNER) == "en"

    def test_choosing_the_film_language_leaves_the_ui_language_alone(self, client):
        set_film_language(_conn(client), OWNER, "ru")

        assert i18n.get_ui_language(_conn(client), OWNER) == "en"
        assert html_lang(client.get("/library").text) == "en"


ROUTE = "/settings/language"
SHELL_PAGES = ("/upload", "/library", "/chat", "/organize", "/people", "/voices")


def _switch(body: str) -> dict[str, str]:
    """The language switch of the top panel: each offered language and its aria-pressed."""
    options = {}
    for e in nav(body).descendants:
        if e.attrs.get("hx-post") == ROUTE:
            options[json.loads(e.attrs.get("hx-vals", "{}")).get("language")] = e.attrs.get(
                "aria-pressed", ""
            )
    assert options, "no language switch in the top panel"
    return options


def _settings_section(client) -> list:
    """The language radios of the ⚙ dialog in the shell and of the fragment it loads."""
    shell = Page(client.get("/library").text)
    dialogs = [
        d
        for d in shell.find_all("dialog")
        if any(e.attrs.get("name") == "language" for e in d.descendants)
    ]
    assert dialogs, "the shell has no ⚙ dialog"
    fragment = Page(client.get("/settings/models").text)
    radios = [e for e in dialogs[0].descendants if e.attrs.get("name") == "language"]
    return radios + fragment.controls("language")


def _checked_languages(radios: list) -> set[str]:
    return {e.attrs["value"] for e in radios if "checked" in e.attrs}


class TestLanguageControls:
    """The language switch in the top panel, the Language section of the ⚙ dialog and the name of the ⚙ button."""

    def test_every_shell_page_offers_both_languages_in_the_top_panel(self, client):
        for page in SHELL_PAGES:
            assert set(_switch(client.get(page).text)) == {"en", "ru"}, page

    def test_the_switch_marks_the_current_language(self, client):
        english = _switch(client.get("/library").text)
        store_language(client, "ru")
        russian = _switch(client.get("/library").text)

        assert english == {"en": "true", "ru": "false"}
        assert russian == {"en": "false", "ru": "true"}

    def test_the_settings_dialog_has_a_language_section_with_english_checked(self, client):
        radios = _settings_section(client)
        shell = Page(client.get("/library").text)

        assert "English" in shell.text and "Русский" in shell.text
        assert ROUTE in shell.targets()
        assert _checked_languages(radios) == {"en"}

    def test_the_settings_dialog_checks_russian_when_it_is_chosen(self, client):
        store_language(client, "ru")

        assert _checked_languages(_settings_section(client)) == {"ru"}

    def test_english_shell_names_the_settings_button_settings(self, client):
        body = client.get("/library").text

        assert html_lang(body) == "en"
        assert Page(body).find_all("button", aria_label="Settings")
        assert [label for label in NAV_LABELS if label in nav_link_texts(body)] == list(NAV_LABELS)


STALE = {"HX-Request": "true", "X-UI-Language": "en"}
MOVES = ("X-UI-Language-Stale", "HX-Refresh", "HX-Redirect", "HX-Location")


def _assert_answered_in_place(response) -> None:
    assert response.status_code == 200
    for header in MOVES:
        assert header not in response.headers, header


class TestLanguagePolls:
    """Regressions: after a language switch in another tab, an htmx request that is not a boosted nav click is answered as usual."""

    def test_a_stale_album_film_poll_is_answered_in_place(self, client):
        store_language(client, "ru")

        _assert_answered_in_place(client.get("/organize?by=memories", headers=STALE))

    def test_a_stale_filter_fragment_is_answered_in_place(self, client):
        store_language(client, "ru")

        response = client.get("/library?t_setting=beach&sort=year_desc", headers=STALE)

        _assert_answered_in_place(response)


WHEN = "2026-08-19T09:12:44Z"
HOSTILE_NAME = '<img src=x onerror="alert(1)">'


def _plan(conn, grain: str) -> dict:
    return build_plan(conn, OWNER, ByDateOrganizer(), grain, generated_at=WHEN)


class TestLanguageRegressions:
    """Regression guards of the UI language that cannot fail before the change."""

    def test_the_plan_document_is_the_same_in_english_and_russian(self, conn):
        add_photo(
            conn,
            photo_id=1,
            content_hash="aaaa1111",
            thumb_key="1.jpg",
            shot_at="2024-03-05T18:30:12",
            bytes=100,
            sources=["dump/IMG_1.jpg"],
        )
        add_photo(
            conn,
            photo_id=2,
            content_hash="bbbb2222",
            thumb_key="2.jpg",
            shot_at="2024-07-02T10:00:00",
            bytes=200,
            sources=["IMG_2.jpg"],
        )
        set_setting(conn, OWNER, SETTING_KEY, "en")
        english = {grain: _plan(conn, grain) for grain in ("day", "month", "year")}

        set_setting(conn, OWNER, SETTING_KEY, "ru")
        russian = {grain: _plan(conn, grain) for grain in ("day", "month", "year")}

        assert russian == english
        assert {f["target"] for f in russian["month"]["files"]} == {
            "March 2024/IMG_1.jpg",
            "July 2024/IMG_2.jpg",
        }

    def test_an_owner_typed_name_stays_escaped_in_a_russian_page(self, client):
        person = add_person(client.app.state.context.conn, name=HOSTILE_NAME)
        store_language(client, "ru")

        body = client.get(f"/people/{person}").text

        page = Page(body)
        assert HOSTILE_NAME in page.text
        assert "x" not in page.images()


PERSON = "Ann"


def _assert_russian_page(client, page: str) -> None:
    response = client.get(page)
    assert response.status_code == 200, page
    body = response.text

    assert html_lang(body) == "ru", page
    links = nav_link_texts(body)
    assert not set(links) & set(NAV_LABELS), (page, links)
    assert all(has_cyrillic(text) for text in links), (page, links)
    assert has_cyrillic(visible_text(main(body))), page


class TestPagesInRussian:
    """With Russian chosen, every page sets `<html lang='ru'>` and shows its fixed text in Russian."""

    def test_every_shell_page_renders_in_russian(self, client):
        store_language(client, "ru")

        for page in SHELL_PAGES:
            _assert_russian_page(client, page)

    def test_the_photo_and_person_leaves_render_in_russian(self, client):
        conn = client.app.state.context.conn
        photo = add_photo(
            conn, content_hash="a1b2c3d4", thumb_key="a1b2c3d4.jpg", shot_at="2024-03-05T09:00:00"
        )
        person = add_person(conn, name=PERSON)
        store_language(client, "ru")

        _assert_russian_page(client, f"/photo/{photo}")
        _assert_russian_page(client, f"/people/{person}")


def _refuse_taken_name(client):
    assert client.post("/people", data={"name": NAME}).status_code == 200
    return client.post("/people", data={"name": NAME})


class TestMessagesInRussian:
    """With Russian chosen, the refusals the UI shows are Russian, with their names and numbers filled in."""

    def test_a_taken_person_name_is_refused_in_russian_with_the_name(self, client):
        store_language(client, "ru")

        response = _refuse_taken_name(client)

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert NAME in detail
        assert has_cyrillic(detail), detail
        assert "already exists" not in detail

    def test_an_empty_person_name_is_refused_in_russian(self, client):
        store_language(client, "ru")

        response = client.post("/people", data={"name": "   "})

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert has_cyrillic(detail), detail
        assert detail != "Give the person a name."


BEACH_FILTER = "/library?t_setting=beach"


def _tag(conn, photo_id: int, dimension: str, label: str) -> None:
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = ? AND label = ?", (dimension, label)
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'siglip')",
        (photo_id, tag_id),
    )


def _beach_and_forest(client) -> None:
    conn = client.app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg")
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg")
    _tag(conn, 1, "setting", "beach")
    _tag(conn, 2, "setting", "forest")


def _sidebar(body: str):
    found = Page(body).find_all("aside")
    assert len(found) == 1, "the library has no filter sidebar"
    return found[0]


def _tag_row(body: str, dimension: str, label: str) -> str:
    rows = [
        row
        for row in _sidebar(body).descendants
        if row.tag == "label"
        and any(
            e.attrs.get("name") == f"t_{dimension}" and e.attrs.get("value") == label
            for e in row.descendants
        )
    ]
    assert len(rows) == 1, f"one sidebar row for {dimension}={label}"
    return rows[0].text


def _chips(body: str) -> list[tuple[str, str]]:
    """Each active filter chip: its label and the link of its × that removes it."""
    chips = []
    for element in Page(body).elements:
        removers = [e for e in element.descendants if e.tag == "a" and e.text == "×"]
        if len(removers) == 1 and element.tag == "span":
            chips.append((element.text.removesuffix("×").strip(), removers[0].attrs["href"]))
    assert chips, "the page has no filter chips"
    return chips


def _tile_count(body: str) -> int:
    return sum(bool(re.match(r"/photo/\d+\?ctx=library", href)) for href in Page(body).links())


class TestLibraryInRussian:
    """With Russian chosen, the library shows dimension names and tag labels in Russian, while filter values in forms, links and URLs stay English."""

    def test_the_sidebar_shows_russian_tag_labels_with_english_values(self, client):
        _beach_and_forest(client)
        store_language(client, "ru")

        body = client.get("/library").text
        row_text = visible_text(_tag_row(body, "setting", "beach"))

        assert has_cyrillic(row_text), row_text
        assert re.search(r"\bbeach\b", row_text) is None, row_text
        assert re.search(r"\bsetting\b", _sidebar(body).text) is None

    def test_an_english_filter_url_gives_the_same_photos_with_russian_chips(self, client):
        _beach_and_forest(client)
        english = client.get(BEACH_FILTER).text
        store_language(client, "ru")

        russian = client.get(BEACH_FILTER).text

        assert _tile_count(russian) == _tile_count(english) == 1
        chips = _chips(russian)
        assert all(has_cyrillic(label) for label, _ in chips), chips
        assert "setting: beach" not in [label for label, _ in chips]
        assert [href for _, href in chips] == [href for _, href in _chips(english)]


def _two_photos_on_5_march_2024(client) -> None:
    conn = client.app.state.context.conn
    add_photo(
        conn,
        photo_id=1,
        content_hash="h1",
        thumb_key="1.jpg",
        shot_at="2024-03-05T09:00:00",
        camera="X-T5",
    )
    add_photo(
        conn,
        photo_id=2,
        content_hash="h2",
        thumb_key="2.jpg",
        shot_at="2024-03-05T09:10:00",
        camera="X-T5",
    )


class TestOrganizeInRussian:
    """With Russian chosen, Organize shows its principle names, grains, date album titles and album descriptions in Russian."""

    def test_a_month_album_has_a_russian_title_and_description(self, client):
        _two_photos_on_5_march_2024(client)
        store_language(client, "ru")

        body = client.get("/organize?by=date&grain=month").text

        text = visible_text(body)
        assert "Март 2024" in text
        assert "March 2024" not in text
        assert "2 фотографии" in text
        assert "2 photos" not in text

    def test_a_day_album_has_a_russian_short_month(self, client):
        _two_photos_on_5_march_2024(client)
        store_language(client, "ru")

        body = client.get("/organize?by=date&grain=day").text

        assert "5 мар. 2024" in visible_text(body)
        assert "5 Mar 2024" not in visible_text(body)

    def test_the_principle_and_grain_names_are_russian(self, client):
        _two_photos_on_5_march_2024(client)
        store_language(client, "ru")

        body = client.get("/organize?by=date").text

        page = Page(body)
        for english in ("By date", "By camera", "By place"):
            assert english not in page.text, english
        shown = {e.text for e in page.elements}
        assert not shown & {"Month", "Day", "Year"}
        assert has_cyrillic(page.text)


SLOT_TITLES = ("Image embeddings", "Caption text", "Captions", "Planner")
MODEL_NAMES = ("gemma4-E2B", "siglip2-so400m-384")


def _notes(client) -> list[str]:
    return [e.text for e in Page(client.get("/settings/models").text).find_all("p") if e.text]


class TestSettingsInRussian:
    """With Russian chosen, the ⚙ dialog shows slot titles, blurbs and model notes in Russian, and the model names do not change."""

    def test_the_slot_titles_and_blurbs_are_russian_and_model_names_stay(self, client):
        store_language(client, "ru")

        body = client.get("/settings/models").text

        page = Page(body)
        headings = [e.text for e in page.find_all("h3")]
        assert headings and not set(SLOT_TITLES) & set(headings), headings
        offered = {e.attrs.get("value") for e in page.elements}
        for name in MODEL_NAMES:
            assert name in offered, name

    def test_the_model_notes_are_russian(self, client):
        english_notes = _notes(client)
        assert english_notes, "the dialog shows no model note"
        store_language(client, "ru")

        russian_notes = _notes(client)

        assert len(russian_notes) == len(english_notes)
        assert all(has_cyrillic(note) for note in russian_notes), russian_notes


class _JsonBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self._inside = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._inside = tag == "script" and ("type", "application/json") in attrs
        if self._inside:
            self.blocks.append("")

    def handle_endtag(self, tag: str) -> None:
        self._inside = False

    def handle_data(self, data: str) -> None:
        if self._inside:
            self.blocks[-1] += data


def _embedded_catalogs(body: str) -> list[dict]:
    reader = _JsonBlocks()
    reader.feed(body)
    return [parsed for parsed in map(json.loads, reader.blocks) if isinstance(parsed, dict)]


def _russian_catalog_of(client, page: str) -> dict:
    store_language(client, "ru")
    catalogs = [
        c
        for c in _embedded_catalogs(client.get(page).text)
        if any(isinstance(v, str) and has_cyrillic(v) for v in c.values())
    ]
    assert catalogs, f"{page} carries no Russian catalog for its scripts"
    return catalogs[0]


class TestScriptsInRussian:
    """With Russian chosen, the page carries the Russian catalog and the script lookup, so the text the page scripts build is Russian."""

    def test_a_russian_page_carries_the_russian_catalog_for_its_scripts(self, client):
        embedded = _russian_catalog_of(client, "/upload")
        full = i18n.catalog("ru")

        for key, value in embedded.items():
            assert key in full, key
            assert value == (full[key] if isinstance(full[key], str) else list(full[key])), key


RESOURCES = {
    "ram_used_mb": 2048,
    "ram_total_mb": 8192,
    "cpu_pct": 5,
    "cpu_c": 51,
    "gpu_pct": 0,
    "gpu_c": None,
    "models": [],
}
PLURAL_CATALOG = {
    "{count} photo": ["{count} фотография", "{count} фотографии", "{count} фотографий"]
}
COUNTS = (0, 1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 101, 111)
HARNESS = r"""
const resbar = { textContent: '' };
globalThis.document = {
  documentElement: { lang: LANG },
  getElementById: (id) => (id === 'i18n-catalog' && CATALOG !== null
    ? { textContent: CATALOG } : (id === 'resbar' ? resbar : null)),
  addEventListener() {},
};
globalThis.window = { addEventListener() {} };
globalThis.setInterval = () => 0;
let resources = {};
globalThis.fetch = async () => ({ json: async () => resources });
(0, eval)(I18N_JS);
(async () => {
  const out = {};
  for (const [name, call] of Object.entries(CALLS)) { out[name] = eval(call); }
  for (const [name, data] of Object.entries(BARS)) {
    resources = data;
    (0, eval)(RESOURCES_JS);
    await new Promise((resolve) => setTimeout(resolve, 0));
    out[name] = resbar.textContent;
  }
  console.log(JSON.stringify(out));
})();
"""


def _page_catalog(client) -> str:
    store_language(client, "ru")
    reader = _JsonBlocks()
    reader.feed(client.get("/library").text)
    found = [
        block
        for block in reader.blocks
        if isinstance(parsed := json.loads(block), dict)
        and any(isinstance(v, str) and has_cyrillic(v) for v in parsed.values())
    ]
    assert found, "the Russian page embeds no catalog"
    return found[0]


def _run(
    catalog: str | None,
    *,
    calls: dict[str, str] | None = None,
    bars: dict[str, dict] | None = None,
    lang: str = "ru",
) -> dict:
    constants = (
        f"const LANG = {json.dumps(lang)};\n"
        f"const CATALOG = {json.dumps(catalog)};\n"
        f"const CALLS = {json.dumps(calls or {})};\n"
        f"const BARS = {json.dumps(bars or {})};\n"
        f"const I18N_JS = {json.dumps((STATIC / 'i18n.js').read_text())};\n"
        f"const RESOURCES_JS = {json.dumps((STATIC / 'resources.js').read_text())};\n"
    )
    done = subprocess.run(
        ["node", "-e", constants + HARNESS], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _russian_form(count: int) -> int:
    if count % 100 in (11, 12, 13, 14):
        return 2
    return {1: 0, 2: 1, 3: 1, 4: 1}.get(count % 10, 2)


class TestScriptsInRussianUnderNode:
    """Under node, `web/static/i18n.js` and a page script run with the catalog that a Russian page embeds, and without it."""

    def test_the_resource_bar_reads_russian_with_the_page_catalog(self, client):
        raw = _page_catalog(client)
        catalog = json.loads(raw)

        out = _run(
            raw,
            bars={"idle": {**RESOURCES, "active": None}, "chat": {**RESOURCES, "active": "chat"}},
        )

        assert out["idle"].startswith(f"{catalog['RAM']} 2.0/8.0 {catalog['GB']}"), out
        assert out["idle"].endswith(f" · {catalog['idle']}"), out
        assert out["chat"].endswith(f" · {catalog[f'activity{CONTEXT_SEPARATOR}chat']}"), out

    def test_the_resource_bar_reads_english_without_a_catalog(self):
        out = _run(
            None,
            lang="en",
            bars={"idle": {**RESOURCES, "active": None}, "chat": {**RESOURCES, "active": "chat"}},
        )

        assert out["idle"] == "RAM 2.0/8.0 GB · CPU 5% 51°C · GPU 0% · idle"
        assert out["chat"] == "RAM 2.0/8.0 GB · CPU 5% 51°C · GPU 0% · chat"

    def test_the_script_lookup_fills_placeholders_and_reads_context_keys(self, client):
        raw = _page_catalog(client)
        catalog = json.loads(raw)
        filled = next(
            key
            for key, value in catalog.items()
            if isinstance(value, str) and re.fullmatch(r"[^{}]*\{\w+\}[^{}]*", key)
        )
        placeholder = re.search(r"\{(\w+)\}", filled).group(1)
        contextual = next(
            key
            for key, value in catalog.items()
            if CONTEXT_SEPARATOR in key and isinstance(value, str) and "{" not in key
        )
        context, _, text = contextual.partition(CONTEXT_SEPARATOR)

        out = _run(
            raw,
            calls={
                "filled": f"t({json.dumps(filled)}, {{ {placeholder}: 503 }})",
                "unfilled": f"t({json.dumps(filled)})",
                "contextual": f"t({json.dumps(text)}, {{ context: {json.dumps(context)} }})",
                "missing": "t('No catalog has {thing}', { thing: 'this' })",
            },
        )

        assert out["filled"] == catalog[filled].replace(f"{{{placeholder}}}", "503")
        assert out["unfilled"] == catalog[filled]
        assert out["contextual"] == catalog[contextual]
        assert out["missing"] == "No catalog has this"

    def test_the_script_plural_picks_the_russian_form_and_english_without_a_catalog(self):
        calls = {str(n): f"tn('{{count}} photo', '{{count}} photos', {n})" for n in COUNTS}

        russian = _run(json.dumps(PLURAL_CATALOG), calls=calls)
        english = _run(None, lang="en", calls=calls)

        forms = PLURAL_CATALOG["{count} photo"]
        assert russian == {
            str(n): forms[_russian_form(n)].replace("{count}", str(n)) for n in COUNTS
        }
        assert english == {str(n): f"{n} photo" if n == 1 else f"{n} photos" for n in COUNTS}


def _shows(html: str, label: str) -> bool:
    shown = Page(html, unread=("select",)).text
    return re.search(rf"\b{re.escape(label)}\b", shown, re.IGNORECASE) is not None


def _card(client, person_id: int) -> str:
    cards = Page(client.get("/people").text, unread=("select",)).find_all(
        "a", href=f"/people/{person_id}"
    )
    assert cards, f"no card of person {person_id} on /people"
    return cards[0].text


def _person(client, name: str, relation: Relation) -> int:
    conn = client.app.state.context.conn
    person_id = add_person(conn, name=name)
    set_relation(conn, OWNER, person_id, relation)
    return person_id


class TestPeopleRelationInRussian:
    """With Russian chosen, the person page and the People card name 'me' «Это я» and a relation in Russian («Жена»)."""

    def test_me_is_named_in_russian_on_the_page_and_the_card(self, client):
        store_language(client, "ru")
        sergey = _person(client, "Сергей", Relation.ME)

        page = main(client.get(f"/people/{sergey}").text)

        assert _shows(page, "Это я")
        assert _shows(_card(client, sergey), "Это я")

    def test_a_relation_is_named_in_russian_on_the_page_and_the_card(self, client):
        store_language(client, "ru")
        anna = _person(client, "Анна", Relation.WIFE)

        page = main(client.get(f"/people/{anna}").text)

        assert _shows(page, "Жена")
        assert _shows(_card(client, anna), "Жена")


OWNER_jobs = 1


REPHRASE_JOB = "a" * 32


SENTENCE = "The water was warm."


@pytest.fixture
def client_jobs(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER_jobs, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


def _ui(client_jobs, language: str) -> None:
    set_setting(client_jobs.app.state.context.conn, OWNER_jobs, "ui_language", language)


def _voice_test_step(client_jobs, stage: str, fraction: float) -> str:
    voice = create_voice(client_jobs.app.state.context.conn, OWNER_jobs, "Mum")
    previews = client_jobs.app.state.voice_previews
    job = PreviewJob(voice.id, "ru", PreviewText("custom", None, None, SENTENCE), "rev")
    with previews.lock:
        previews.run += 1
        previews.state = {"state": "running", "run": previews.run, "job": job,
                          "stage": stage, "fraction": fraction}
    return Page(client_jobs.get("/voices/preview").text).text


def _hearing_step(client_jobs, stage: str, fraction: float) -> str:
    voice = create_voice(client_jobs.app.state.context.conn, OWNER_jobs, "Mum")
    hearings = client_jobs.app.state.voice_hearings
    with hearings.lock:
        hearings.current = {"voice_id": voice.id, "pass": 1, "stage": stage,
                            "fraction": fraction}
    return Page(client_jobs.get(f"/voices/hearing?voice={voice.id}").text).text


def _rephrase_state(client_jobs, stage: str, fraction: float, film_language: str) -> dict:
    jobs = client_jobs.app.state.rephrases
    with jobs.lock:
        jobs.state = {"job": REPHRASE_JOB, "key": "memory-0", "language": film_language,
                      "state": "running", "stage": stage, "fraction": fraction}
    response = client_jobs.get(f"/feed/memory-0/narration/rephrase/{REPHRASE_JOB}")
    assert response.status_code == 200
    return response.json()


def _hearing_labels(conn, tmp_path) -> list[str]:
    voices = HookedStorage(tmp_path / "voices")
    voice = create_voice(conn, OWNER_jobs, "Mum")
    a_take(conn, voices, voice.id, 220.0)
    a_take(conn, voices, voice.id, 330.0)
    labels: list[str] = []
    hear_takes(conn, FakeASR(), voices, OWNER_jobs, voice.id,
               progress=lambda stage, _fraction: labels.append(stage))
    return [label for label in labels if label.startswith("hearing the words")]


@pytest.mark.parametrize(("stage", "fraction", "line"), [
    ("generating the voice — about 12s left", 0.40, "создаём голос — осталось около 12 с · 40%"),
    ("generating the voice — nearly there", 0.95, "создаём голос — почти готово · 95%"),
], ids=["time-left", "at-its-end"])
def test_a_russian_voice_test_line_is_all_russian(client_jobs, stage, fraction, line):
    _ui(client_jobs, "ru")

    assert line in _voice_test_step(client_jobs, stage, fraction)


def test_a_russian_voice_hearing_line_is_all_russian(client_jobs):
    _ui(client_jobs, "ru")

    step = _hearing_step(client_jobs, "hearing the words · take 2 of 5", 0.20)

    assert "распознаём слова · дубль 2 из 5 · 20%" in step


def test_the_take_count_the_hearing_job_reports_reads_in_russian(conn, tmp_path):
    labels = _hearing_labels(conn, tmp_path)

    assert labels, "the hearing job reported no stage"
    assert i18n.job_stage_line("ru", labels[-1]) == "распознаём слова · дубль 2 из 2"


@pytest.mark.parametrize(("stage", "fraction", "line"), [
    ("writing new words — about 40s left", 0.40, "пишем новые слова — осталось около 40 с"),
    ("writing new words — nearly there", 0.89, "пишем новые слова — почти готово"),
], ids=["time-left", "at-its-end"])
def test_a_russian_rephrase_state_sends_the_russian_stage_line(client_jobs, stage, fraction, line):
    _ui(client_jobs, "ru")

    state = _rephrase_state(client_jobs, stage, fraction, "en")

    assert state["stage"] == line
    assert state["percent"] == round(fraction * 100)


def test_the_rephrase_panel_estimate_text_is_russian():
    estimate = i18n.translate("ru", "{stage} · {percent}% (estimate)",
                              stage=i18n.job_stage_line(
                                  "ru", "writing new words — about 40s left"),
                              percent=40)

    assert estimate == "пишем новые слова — осталось около 40 с · 40% (оценка)"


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


def test_an_english_rephrase_state_of_a_russian_film_stays_english(client_jobs):
    _ui(client_jobs, "en")

    state = _rephrase_state(client_jobs, "writing new words — about 40s left", 0.40, "ru")

    assert state["stage"] == "writing new words — about 40s left"
    assert i18n.job_stage_line("en", state["stage"]) == state["stage"]


OWNER_countdown = 1


PROGRESS = "/feed/memory-0/prepare/progress?lang=ru"


TICK_DEADLINE_S = 5.0


@pytest.fixture
def client_countdown(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER_countdown, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    set_setting(conn, OWNER_countdown, "ui_language", "ru")
    with TestClient(app) as test_client:
        yield test_client


def _step(client_countdown, stage: str, fraction: float) -> str:
    client_countdown.app.state.feed_building = ("memory-0", "ru")
    client_countdown.app.state.feed_progress = {"stage": stage, "fraction": fraction}
    return client_countdown.get(PROGRESS).text


@pytest.mark.parametrize(("stage", "fraction", "line"), [
    ("recording the voice — about 31s left", 0.52, "записываем голос — осталось около 31 с · 52%"),
    ("composing the music — about 45s left", 0.93, "сочиняем музыку — осталось около 45 с · 93%"),
], ids=["seconds", "two-digit-other-stage"])
def test_a_russian_seconds_countdown_is_all_russian_on_the_prepare_fragment(
        client_countdown, stage, fraction, line):
    assert line in Page(_step(client_countdown, stage, fraction)).text


def test_a_countdown_after_an_unknown_stage_keeps_the_stage_escaped(client_countdown):
    page = Page(_step(client_countdown, "<img src=x onerror=alert(1)> — about 31s left", 0.52))

    assert page.find_all("img") == []
    assert "<img src=x onerror=alert(1)> — осталось около 31 с · 52%" in page.text


@pytest.mark.parametrize(("label", "expected"), [
    pytest.param("composing the music — about 3 min left",
                 "сочиняем музыку — осталось около 3 мин", id="minutes"),
    pytest.param("composing the music — nearly there",
                 "сочиняем музыку — почти готово", id="end"),
    pytest.param("recording the voice — about 1 min left",
                 "записываем голос — осталось около 1 мин", id="one-minute"),
    pytest.param("recording the voice", "записываем голос", id="plain"),
    pytest.param("composing the music — about 3 hours left",
                 "сочиняем музыку — about 3 hours left", id="unknown-countdown-suffix"),
])
def test_the_minutes_and_end_forms_are_russian(label, expected):
    assert i18n.job_stage_line("ru", label) == expected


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


@pytest.mark.parametrize("label", [
    pytest.param("baking bread", id="unknown-stage"),
    pytest.param("{seconds}s", id="braces"),
    pytest.param("warming up — {minutes}", id="braces-after-dash"),
    pytest.param("x · take two of five", id="take-without-numbers"),
    pytest.param("<b>odd</b>", id="markup"),
])
def test_an_unknown_russian_stage_line_comes_back_unchanged(label):
    assert i18n.job_stage_line("ru", label) == label
