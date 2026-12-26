"""A page left in an older UI language moves to the current one (design §13.2).

The server side: a boosted nav click from a page in another language is answered as
usual and marked `X-UI-Language-Stale`; a timed poll, a fragment or a POST is never
marked, so nothing running in the page stops. The page side: `web/static/i18n.js` loads
a marked nav click in full, and reloads a page the browser restored from its bfcache or
from htmx's history cache — unless the page has work in flight (an upload).
"""

import json
import pathlib
import subprocess

import pytest
from fastapi.testclient import TestClient

from db.settings import set_setting
from tests.pages import Page, html_lang, visible_text
from tests.test_web_voices import needs_node
from web.app import create_app

OWNER = 1
SETTING_KEY = "ui_language"
FILTERED = "/library?t_setting=beach&sort=year_desc"
PERSON = "Ann"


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

    assert response.status_code == 200
    assert response.headers["X-UI-Language-Stale"] == "1"
    assert html_lang(response.text) == "ru"
    assert "HX-Redirect" not in response.headers and "HX-Refresh" not in response.headers


# Each is polled every 1-2 s by a page that may have work running (§13.2).
@pytest.mark.parametrize("poll", ["/upload/progress", "/settings/models", "/voices/preview",
                                  "/voices/hearing"])
def test_a_timed_poll_from_an_english_page_after_a_switch_never_moves_it(client, poll):
    _choose(client, "ru")

    response = client.get(poll, headers={"HX-Request": "true", "X-UI-Language": "en"})

    assert "X-UI-Language-Stale" not in response.headers
    assert "HX-Refresh" not in response.headers and "HX-Redirect" not in response.headers


def test_an_htmx_get_from_a_page_in_the_current_language_is_answered(client):
    _choose(client, "ru")

    response = client.get(FILTERED, headers={"HX-Request": "true", "HX-Boosted": "true",
                                             "X-UI-Language": "ru"})

    assert response.status_code == 200
    assert "X-UI-Language-Stale" not in response.headers


def test_a_post_from_an_english_page_after_a_switch_is_still_done(client):
    _choose(client, "ru")

    response = client.post("/people", data={"name": PERSON},
                           headers={"HX-Request": "true", "X-UI-Language": "en"})

    assert response.status_code == 200
    assert PERSON in visible_text(response.text)
    assert "X-UI-Language-Stale" not in response.headers and "HX-Refresh" not in response.headers


def test_a_request_with_no_page_language_is_answered(client):
    _choose(client, "ru")

    assert client.get(FILTERED, headers={"HX-Request": "true"}).status_code == 200
    assert client.get(FILTERED).status_code == 200


def test_every_page_sends_its_language_with_its_htmx_requests(client):
    _choose(client, "ru")

    for page in ("/library", "/upload", "/people"):
        [body] = Page(client.get(page).text).find_all("body")
        assert json.loads(body.attrs["hx-headers"]) == {"X-UI-Language": "ru"}


def test_the_current_language_is_read_without_a_cache(client):
    _choose(client, "ru")

    response = client.get("/settings/language")

    assert response.json() == {"language": "ru"}
    assert response.headers["Cache-Control"] == "no-store"


# `i18n.js` in node, with a fake page: `PAGE` is the page's own language, `NOW` the
# owner's, `EVENT` what the browser fires.
HARNESS = r"""
const { PAGE, NOW, EVENT, CATALOG, BUSY } = /* DATA */;
const listeners = { window: {}, document: {} };
const out = { fetched: 0, reloaded: 0, assigned: null, swapped: null };
globalThis.window = { addEventListener: (name, run) => { listeners.window[name] = run; } };
globalThis.document = {
  documentElement: { lang: PAGE },
  getElementById: (id) => (id === 'i18n-catalog' ? { textContent: JSON.stringify(CATALOG) } : null),
  addEventListener: (name, run) => { listeners.document[name] = run; },
};
globalThis.location = { reload: () => { out.reloaded += 1; },
                        assign: (url) => { out.assigned = url; } };
const swap = (stale) => {
  const detail = { shouldSwap: true, pathInfo: { requestPath: '/library?sort=year_desc' },
                   xhr: { getResponseHeader: (name) => (stale && name === 'X-UI-Language-Stale' ? '1' : null) } };
  listeners.document['htmx:beforeSwap']({ detail });
  out.swapped = detail.shouldSwap;
};
globalThis.fetch = async () => { out.fetched += 1; return { json: async () => ({ language: NOW }) }; };
/* I18N */
(async () => {
  if (BUSY) { pageWork.begin('upload'); }
  if (EVENT === 'swap-stale') { swap(true); }
  if (EVENT === 'swap-current') { swap(false); }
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


def _page(page: str, now: str, event: str, catalog: dict | None = None, *,
          busy: bool = False) -> dict:
    lookup = pathlib.Path("web/static/i18n.js").read_text()
    data = json.dumps({"PAGE": page, "NOW": now, "EVENT": event, "CATALOG": catalog or {},
                       "BUSY": busy})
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


@needs_node
def test_a_marked_nav_click_loads_the_clicked_url_in_full():
    out = _page("en", "ru", "swap-stale")

    assert out["assigned"] == "/library?sort=year_desc"
    assert out["swapped"] is False
    assert out["reloaded"] == 0


@needs_node
def test_a_nav_click_in_the_current_language_is_swapped_as_usual():
    out = _page("ru", "ru", "swap-current")

    assert out["assigned"] is None and out["swapped"] is True


@needs_node
def test_a_marked_nav_click_during_an_upload_keeps_the_page():
    out = _page("en", "ru", "swap-stale", busy=True)

    assert out["assigned"] is None and out["swapped"] is True and out["reloaded"] == 0


@needs_node
def test_a_bfcache_return_during_an_upload_keeps_the_page():
    out = _page("en", "ru", "pageshow", busy=True)

    assert out["reloaded"] == 0


# `upload.js` with `i18n.js`, in node: Upload starts, the first request is held, and a
# marked nav click arrives while the folder is being sent and again after it ended.
UPLOAD_HARNESS = r"""
const out = { during: null, after: null };
const listeners = {};
const element = () => ({ listeners: {}, addEventListener(name, run) { this.listeners[name] = run; },
                         textContent: '', disabled: false, value: 0, max: 1, files: [],
                         replaceChildren() {}, appendChild() {} });
const nodes = { picker: element(), start: element(), clear: element(), status: element(),
                bar: element(), 'upload-failures': element() };
globalThis.window = { addEventListener() {} };
globalThis.document = {
  documentElement: { lang: 'en' },
  getElementById: (id) => nodes[id] || null,
  querySelector: () => null,
  createElement: () => element(),
  addEventListener: (name, run) => { listeners[name] = run; },
};
globalThis.location = { reload() {}, assign: (url) => { out.assigned = url; } };
globalThis.Worker = class {
  postMessage() { setImmediate(() => this.onmessage({ data: { type: 'done' } })); }
  terminate() {}
};
let release = null;
globalThis.fetch = () => new Promise((_, reject) => { release = reject; });
const flush = async () => { for (let i = 0; i < 10; i += 1) await new Promise((r) => setImmediate(r)); };
const swap = () => {
  out.assigned = null;
  const detail = { shouldSwap: true, pathInfo: { requestPath: '/library' },
                   xhr: { getResponseHeader: (name) => (name === 'X-UI-Language-Stale' ? '1' : null) } };
  listeners['htmx:beforeSwap']({ detail });
  return { swapped: detail.shouldSwap, assigned: out.assigned };
};
/* I18N */
/* UPLOAD */
(async () => {
  nodes.start.listeners.click();
  await flush();
  out.during = swap();
  release(new Error('down'));
  await flush();
  out.after = swap();
  out.status = nodes.status.textContent;
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_a_language_switch_elsewhere_never_reloads_a_page_that_is_uploading():
    static = pathlib.Path("web/static")
    script = (UPLOAD_HARNESS.replace("/* I18N */", (static / "i18n.js").read_text())
              .replace("/* UPLOAD */", (static / "upload.js").read_text()))
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30,
                          check=False)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)

    assert out["during"] == {"swapped": True, "assigned": None}
    assert out["after"] == {"swapped": False, "assigned": "/library"}
    assert out["status"].startswith("upload failed")
