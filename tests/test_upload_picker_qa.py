"""The folder pick of the upload page (design §3.2b, TECH-78).

The folder input takes a whole folder with no file-type filter. The pick handler of
`web/static/upload.js` runs under node with the real `web/static/i18n.js` and a fake
page: a pick that holds no photos, at any depth, says so instead of "folder already
added", in the page's language.
"""

import json
import pathlib
import subprocess
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

import i18n
from web.app import create_app

STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
NODE_TIMEOUT_S = 30
NO_PHOTOS = "no photos found in the chosen folder or its subfolders — {count} photos selected"
NO_PHOTOS_RU = "В выбранной папке и её подпапках нет фотографий — выбрано фотографий: {count}"

HARNESS = r"""
const vm = require('vm');
const DATA = /* DATA */;
const elements = {};
function element(id) {
  return {
    id, textContent: '', value: '', files: [], dataset: {}, listeners: {},
    disabled: id === 'start' || id === 'clear',
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    appendChild() {}, replaceChildren() {},
  };
}
globalThis.document = {
  getElementById: (id) => (id === 'i18n-catalog'
    ? { textContent: JSON.stringify(DATA.catalog) }
    : (elements[id] ||= element(id))),
  createElement: () => element('li'),
  querySelector: () => null,
  addEventListener() {},
  documentElement: { lang: DATA.lang },
};
globalThis.window = {};
vm.runInThisContext(DATA.i18nJs, { filename: 'i18n.js' });
vm.runInThisContext(DATA.uploadJs, { filename: 'upload.js' });
const states = DATA.picks.map((paths) => {
  elements.picker.files = paths.map((path) => ({ name: path.split('/').pop(), webkitRelativePath: path }));
  elements.picker.listeners.change.forEach((handler) => handler());
  return {
    status: elements.status.textContent,
    upload: !elements.start.disabled,
    clear: !elements.clear.disabled,
  };
});
console.log(JSON.stringify(states));
"""


def _pick(picks: list[list[str]], language: str = "en") -> list[dict]:
    data = {
        "picks": picks,
        "lang": language,
        "catalog": dict(i18n.script_catalog(language)),
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
        "uploadJs": (STATIC / "upload.js").read_text(encoding="utf-8"),
    }
    script = HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True
    )
    return json.loads(result.stdout)


class _PickerInput(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.attrs: dict[str, str | None] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = dict(attrs)
        if tag == "input" and found.get("id") == "picker":
            self.attrs = found


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_folder_input_takes_a_whole_folder_without_a_type_filter(client):
    page = _PickerInput()
    page.feed(client.get("/upload").text)

    assert page.attrs is not None
    assert "webkitdirectory" in page.attrs
    assert "accept" not in page.attrs


def test_a_folder_whose_subfolder_holds_only_a_video_says_no_photos_were_found():
    [state] = _pick([["Root/A/clip.mov"]])

    assert state == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_non_photo_files_at_every_depth_are_skipped_and_reported():
    [state] = _pick(
        [
            [
                "Root/A/notes.txt",
                "Root/A/B/sidecar.xmp",
                "Root/A/B/C/movie.MP4",
                "Root/A/B/C/clip.mov",
            ]
        ]
    )

    assert state == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_a_pick_with_no_files_says_no_photos_and_leaves_upload_off():
    [state] = _pick([[]])

    assert state == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_a_pick_with_no_files_after_a_selection_keeps_upload_on():
    first, second = _pick([["Root/A/x.jpg", "Root/A/B/C/y.cr2"], []])

    assert first["upload"] is True
    assert second == {"status": NO_PHOTOS.format(count=2), "upload": True, "clear": True}


def test_the_russian_page_says_no_photos_were_found_in_russian():
    [state] = _pick([["Root/A/clip.mov"]], language="ru")

    assert state["status"] == NO_PHOTOS_RU.format(count=0)


def test_a_pick_of_only_a_video_of_an_added_folder_is_not_reported_as_already_added():
    first, second = _pick([["Root/A/x.jpg", "Root/A/B/C/y.cr2"], ["Root/A/clip.mov"]])

    assert first["upload"] is True
    assert second == {"status": NO_PHOTOS.format(count=2), "upload": True, "clear": True}
