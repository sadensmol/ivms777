"""The library's folder list on `/upload` (design §3.2c, TECH-78 PR round 1).

The list is its own fragment (`GET /upload/folders`) that the page reloads when an
upload ends, finished or failed. A folder name is data: no quote in it can reach an
inline script handler of the list.
"""

import json
import pathlib
import re
import subprocess
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from tests.fixtures import jpeg_bytes, sha
from web.app import create_app

STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
TEMPLATES = STATIC.parent / "templates"
NODE_TIMEOUT_S = 30
QUOTED_NAME = "Tom's trip');alert(document.cookie);//"
INLINE_HANDLER_WITH_TEXT = re.compile(r'\son[a-z]+\s*=\s*"[^"]*(\{\{|\{%|confirm\()')

HARNESS = r"""
const vm = require('vm');
const DATA = /* DATA */;
const elements = {};
function element(id) {
  return {
    id, textContent: '', value: '', files: [], dataset: {}, listeners: {}, disabled: false,
    max: 1, addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    appendChild() {}, replaceChildren() {},
  };
}
const triggered = [];
let ended = false;
const htmx = { trigger: (target, event) => triggered.push([target, event]) };
globalThis.htmx = htmx;
globalThis.window = { htmx };
globalThis.document = {
  getElementById: (id) => (id === 'i18n-catalog' ? { textContent: '{}' } : (elements[id] ||= element(id))),
  createElement: () => element('li'),
  querySelector: () => null,
  addEventListener() {},
  documentElement: { lang: 'en' },
};
globalThis.Worker = class {
  postMessage() { setTimeout(() => this.onmessage({ data: { type: 'done' } }), 0); }
  terminate() {}
};
const ANSWERS = {
  '/api/upload/start': { upload_id: 1 },
  '/api/upload/probe': { needed: [] },
  '/api/upload/finish': { sent: 0, offered: 0, failed: 0 },
};
globalThis.fetch = async (url) => ({
  ok: DATA.answer === 200, status: DATA.answer, json: async () => ANSWERS[url],
});
vm.runInThisContext(DATA.i18nJs, { filename: 'i18n.js' });
globalThis.pageWork = { begin() {}, end() { ended = true; } };
vm.runInThisContext(DATA.uploadJs, { filename: 'upload.js' });
elements.start.listeners.click.forEach((handler) => handler());
const deadline = Date.now() + 5000;
(function waitForEnd() {
  if (ended || Date.now() > deadline) {
    console.log(JSON.stringify({ ended, triggered, status: elements.status.textContent }));
    return;
  }
  setTimeout(waitForEnd, 5);
})();
"""


def _upload_ends(answer: int) -> dict:
    data = {
        "answer": answer,
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
        "uploadJs": (STATIC / "upload.js").read_text(encoding="utf-8"),
    }
    script = HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True
    )
    return json.loads(result.stdout)


class _Elements(HTMLParser):
    """Every start tag with its attributes, entity-decoded as a browser decodes them."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, {name: value or "" for name, value in attrs}))


def _elements(html: str) -> list[tuple[str, dict[str, str]]]:
    parser = _Elements()
    parser.feed(html)
    return parser.tags


def _folder_rows(html: str) -> list[tuple[str, str]]:
    class Rows(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[tuple[str, str]] = []
            self._field: str | None = None
            self._name = ""

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            classes = (dict(attrs).get("class") or "").split()
            if tag == "span" and "folder-name" in classes:
                self._field = "name"
            elif tag == "span" and "muted" in classes and self._name:
                self._field = "count"

        def handle_data(self, data: str) -> None:
            if self._field == "name":
                self._name = data
            elif self._field == "count":
                self.rows.append((self._name, data))
                self._name = ""
            self._field = None

    parser = Rows()
    parser.feed(html)
    return parser.rows


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _upload_one_photo(client: TestClient, root_label: str) -> None:
    data = jpeg_bytes()
    upload_id = client.post("/api/upload/start", json={"root_label": root_label}).json()[
        "upload_id"
    ]
    sent = client.post(
        "/api/upload/file",
        data={"upload_id": upload_id, "rel_path": f"{root_label}/a.jpg", "content_hash": sha(data)},
        files={"file": ("a.jpg", data, "image/jpeg")},
    )
    assert sent.status_code == 200


def test_the_upload_page_holds_the_folder_list_as_a_refreshable_fragment(client):
    folders = [
        attrs
        for tag, attrs in _elements(client.get("/upload").text)
        if attrs.get("id") == "folders"
    ]

    assert folders == [
        {
            "id": "folders",
            "hx-get": "/upload/folders",
            "hx-trigger": "refresh",
            "hx-swap": "outerHTML",
        }
    ]


def test_the_folder_fragment_lists_a_folder_uploaded_after_the_page_loaded(client):
    assert _folder_rows(client.get("/upload/folders").text) == []

    _upload_one_photo(client, "Trip2026")
    response = client.get("/upload/folders")

    assert response.status_code == 200
    assert response.text.lstrip().startswith('<div id="folders"')
    assert "<html" not in response.text
    assert _folder_rows(response.text) == [("Trip2026", "1 photo")]


def test_an_empty_library_fragment_says_there_are_no_folders(client):
    response = client.get("/upload/folders")

    assert response.status_code == 200
    assert "No folders yet — add one below." in response.text


def test_a_finished_upload_reloads_the_folder_list():
    result = _upload_ends(200)

    assert result["ended"] is True
    assert ["#folders", "refresh"] in result["triggered"]
    assert ["#progress", "refresh"] in result["triggered"]


def test_a_failed_upload_still_reloads_the_folder_list():
    result = _upload_ends(500)

    assert result["ended"] is True
    assert result["status"].startswith("upload failed:")
    assert result["triggered"] == [["#folders", "refresh"]]


@pytest.mark.parametrize("url", ["/upload", "/upload/folders"])
def test_a_folder_name_with_a_quote_never_reaches_an_inline_script_handler(client, url):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})

    handlers = [
        value
        for _, attrs in _elements(client.get(url).text)
        for name, value in attrs.items()
        if name.startswith("on")
    ]

    assert [handler for handler in handlers if QUOTED_NAME in handler] == []


def test_the_delete_form_of_a_quoted_folder_name_sends_the_name_unchanged(client):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})

    sent = [
        attrs["value"]
        for tag, attrs in _elements(client.get("/upload/folders").text)
        if tag == "input" and attrs.get("name") == "root_label"
    ]

    assert sent == [QUOTED_NAME]


def test_the_delete_button_of_a_quoted_folder_name_asks_first_with_the_name_as_data(client):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})
    page = _elements(client.get("/upload").text)

    buttons = [
        attrs
        for tag, attrs in page
        if tag == "button"
        and "reprocess-btn" in attrs.get("class", "").split()
        and QUOTED_NAME in attrs.get("data-confirm", "")
    ]
    scripts = [attrs["src"] for tag, attrs in page if tag == "script" and "src" in attrs]

    assert len(buttons) == 1
    assert "js-confirm" in buttons[0]["class"].split()
    assert any(src.startswith("/static/confirm.js") for src in scripts)


def test_no_template_writes_text_or_a_confirm_into_an_inline_handler():
    found = [
        f"{path.name}: {match.group(0)}"
        for path in sorted(TEMPLATES.glob("*.html"))
        for match in INLINE_HANDLER_WITH_TEXT.finditer(path.read_text(encoding="utf-8"))
    ]

    assert found == []
