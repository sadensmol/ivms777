"""A page left in an older UI language moves to the current one (design §13.2).

The server side: an htmx GET that says it comes from a page in another language gets a
full navigation (HX-Redirect for a boosted nav click, HX-Refresh for any other GET).
The page side: `web/static/i18n.js` reloads a page the browser restored from its
bfcache or from htmx's history cache when the owner's language changed meanwhile.
"""

import json
import pathlib
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from db.settings import set_setting
from web.app import create_app

OWNER = 1
SETTING_KEY = "ui_language"
FILTERED = "/library?t_setting=beach&sort=year_desc"
PERSON = "Ann"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _choose(client, language: str) -> None:
    set_setting(client.app.state.context.conn, OWNER, SETTING_KEY, language)


def test_a_boosted_click_from_an_english_page_after_a_switch_goes_to_its_url(client):
    _choose(client, "ru")

    response = client.get(FILTERED, headers={"HX-Request": "true", "HX-Boosted": "true",
                                             "X-UI-Language": "en"})

    assert response.status_code == 204
    assert response.headers["HX-Redirect"] == FILTERED
    assert "HX-Refresh" not in response.headers


def test_another_htmx_get_from_an_english_page_after_a_switch_reloads_it(client):
    _choose(client, "ru")

    response = client.get("/upload/progress", headers={"HX-Request": "true",
                                                       "X-UI-Language": "en"})

    assert response.status_code == 204
    assert response.headers["HX-Refresh"] == "true"
    assert "HX-Redirect" not in response.headers


def test_an_htmx_get_from_a_page_in_the_current_language_is_answered(client):
    _choose(client, "ru")

    response = client.get(FILTERED, headers={"HX-Request": "true", "HX-Boosted": "true",
                                             "X-UI-Language": "ru"})

    assert response.status_code == 200
    assert "HX-Redirect" not in response.headers and "HX-Refresh" not in response.headers


def test_a_post_from_an_english_page_after_a_switch_is_still_done(client):
    _choose(client, "ru")

    response = client.post("/people", data={"name": PERSON},
                           headers={"HX-Request": "true", "X-UI-Language": "en"})

    assert response.status_code == 200
    assert PERSON in response.text
    assert "HX-Refresh" not in response.headers


def test_a_request_with_no_page_language_is_answered(client):
    _choose(client, "ru")

    assert client.get(FILTERED, headers={"HX-Request": "true"}).status_code == 200
    assert client.get(FILTERED).status_code == 200


def test_every_page_sends_its_language_with_its_htmx_requests(client):
    _choose(client, "ru")

    for page in ("/library", "/upload", "/people"):
        assert """<body hx-headers='{"X-UI-Language": "ru"}'>""" in client.get(page).text


def test_the_current_language_is_read_without_a_cache(client):
    _choose(client, "ru")

    response = client.get("/settings/language")

    assert response.json() == {"language": "ru"}
    assert response.headers["Cache-Control"] == "no-store"


# `i18n.js` in node, with a fake page: `PAGE` is the page's own language, `NOW` the
# owner's, `EVENT` what the browser fires.
HARNESS = r"""
const { PAGE, NOW, EVENT, CATALOG } = /* DATA */;
const listeners = { window: {}, document: {} };
const out = { fetched: 0, reloaded: 0 };
globalThis.window = { addEventListener: (name, run) => { listeners.window[name] = run; } };
globalThis.document = {
  documentElement: { lang: PAGE },
  getElementById: (id) => (id === 'i18n-catalog' ? { textContent: JSON.stringify(CATALOG) } : null),
  addEventListener: (name, run) => { listeners.document[name] = run; },
};
globalThis.location = { reload: () => { out.reloaded += 1; } };
globalThis.fetch = async () => { out.fetched += 1; return { json: async () => ({ language: NOW }) }; };
/* I18N */
(async () => {
  if (EVENT === 'pageshow') { listeners.window.pageshow({ persisted: true }); }
  if (EVENT === 'pageshow-fresh') { listeners.window.pageshow({ persisted: false }); }
  if (EVENT === 'history') { listeners.document['htmx:historyRestore']({}); }
  for (let i = 0; i < 5; i += 1) { await new Promise((resolve) => setImmediate(resolve)); }
  out.text = t('Pause');
  out.context = t('idle', { context: 'activity' });
  out.filled = t('hashing {done} / {total}', { done: 2, total: 5 });
  out.plural = [1, 3, 5, 21].map((count) => tn('{count} photo', '{count} photos', count));
  console.log(JSON.stringify(out));
})();
"""

RUSSIAN = {"Pause": "Пауза", "activity\u0004idle": "простой",
           "hashing {done} / {total}": "считаем хеши {done} / {total}",
           "{count} photo": ["{count} фотография", "{count} фотографии", "{count} фотографий"]}


def _page(page: str, now: str, event: str, catalog: dict | None = None) -> dict:
    lookup = pathlib.Path("web/static/i18n.js").read_text()
    data = json.dumps({"PAGE": page, "NOW": now, "EVENT": event, "CATALOG": catalog or {}})
    script = HARNESS.replace("/* DATA */", data).replace("/* I18N */", lookup)
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_a_page_back_from_the_bfcache_in_an_old_language_reloads():
    out = _page("en", "ru", "pageshow")

    assert out["fetched"] == 1 and out["reloaded"] == 1


@needs_node
def test_a_page_back_from_the_bfcache_in_the_current_language_stays():
    out = _page("ru", "ru", "pageshow")

    assert out["fetched"] == 1 and out["reloaded"] == 0


@needs_node
def test_a_freshly_loaded_page_asks_nothing():
    out = _page("en", "ru", "pageshow-fresh")

    assert out["fetched"] == 0 and out["reloaded"] == 0


@needs_node
def test_a_page_htmx_restores_from_its_history_in_an_old_language_reloads():
    out = _page("en", "ru", "history")

    assert out["reloaded"] == 1


@needs_node
def test_the_lookup_speaks_the_page_catalog_and_english_without_one():
    russian = _page("ru", "ru", "none", RUSSIAN)
    english = _page("en", "en", "none")

    assert russian["text"] == "Пауза"
    assert russian["context"] == "простой"
    assert russian["filled"] == "считаем хеши 2 / 5"
    assert russian["plural"] == ["1 фотография", "3 фотографии", "5 фотографий", "21 фотография"]
    assert english["text"] == "Pause"
    assert english["context"] == "idle"
    assert english["filled"] == "hashing 2 / 5"
    assert english["plural"] == ["1 photo", "3 photos", "5 photos", "21 photos"]
