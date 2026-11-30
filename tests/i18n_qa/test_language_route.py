"""`POST /settings/language` (PLAN S3): AC1 (reload in place), AC3 (stored, refused)
and AC13 (independent of the film language)."""

from fastapi.testclient import TestClient

import i18n
from db.settings import get_setting, set_setting
from feed.language import get_language as get_film_language
from feed.language import set_language as set_film_language
from tests.i18n_qa.support import OWNER, SETTING_KEY, html_lang
from web.app import create_app

UNKNOWN_LANGUAGE = "de"
HISTORY_HEADERS = ("HX-Push-Url", "HX-Replace-Url", "HX-Redirect", "HX-Location")


def _choose(client, language: str):
    return client.post("/settings/language", data={"language": language})


def _conn(client):
    return client.app.state.context.conn


def test_choosing_russian_reloads_the_same_page_without_a_history_entry(client):
    response = _choose(client, "ru")

    assert response.status_code == 204
    assert response.headers.get("HX-Refresh") == "true"
    for header in HISTORY_HEADERS:
        assert header not in response.headers, header


def test_choosing_english_after_russian_reloads_again(client):
    _choose(client, "ru")

    response = _choose(client, "en")

    assert response.status_code == 204
    assert response.headers.get("HX-Refresh") == "true"
    assert i18n.get_ui_language(_conn(client), OWNER) == "en"


def test_an_unknown_language_from_the_switch_is_refused_without_a_reload(client):
    response = _choose(client, UNKNOWN_LANGUAGE)

    assert response.status_code == 400
    assert "HX-Refresh" not in response.headers


def test_the_chosen_language_is_stored_for_the_owner(client):
    _choose(client, "ru")

    assert get_setting(_conn(client), OWNER, SETTING_KEY) == "ru"
    assert html_lang(client.get("/library").text) == "ru"


def test_the_chosen_language_survives_a_restart(settings, fake_models):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as first:
        assert _choose(first, "ru").status_code == 204

    with TestClient(create_app(settings)) as restarted:
        assert html_lang(restarted.get("/upload").text) == "ru"


def test_an_unknown_language_is_a_400_and_changes_nothing(client):
    _choose(client, "ru")

    response = _choose(client, UNKNOWN_LANGUAGE)

    assert response.status_code == 400
    assert get_setting(_conn(client), OWNER, SETTING_KEY) == "ru"


def test_an_unknown_stored_value_renders_english(client):
    set_setting(_conn(client), OWNER, SETTING_KEY, UNKNOWN_LANGUAGE)

    body = client.get("/library").text

    assert html_lang(body) == "en"
    assert 'aria-label="Settings"' in body


def test_choosing_the_ui_language_leaves_the_film_language_alone(client):
    _choose(client, "ru")

    assert i18n.get_ui_language(_conn(client), OWNER) == "ru"
    assert get_film_language(_conn(client), OWNER) == "en"


def test_choosing_the_film_language_leaves_the_ui_language_alone(client):
    set_film_language(_conn(client), OWNER, "ru")

    assert i18n.get_ui_language(_conn(client), OWNER) == "en"
    assert html_lang(client.get("/library").text) == "en"
