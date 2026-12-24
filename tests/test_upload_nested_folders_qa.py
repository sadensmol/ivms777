"""Nested folders in an upload (design §3.2b, TECH-78): photos in subfolders at any
depth are picked with their full path, stored with it, and counted under the chosen
top folder.

The pick tests run the pick handler of `web/static/upload.js` under node with a fake
page; the server test drives the upload API.
"""

import json
import pathlib
import re
import subprocess

import pytest
from fastapi.testclient import TestClient

from tests.fixtures import jpeg_bytes, sha
from web.app import create_app

STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
NODE_TIMEOUT_S = 30
NESTED_PICK = ["Root/A/x.jpg", "Root/A/B/C/y.cr2", "Root/A/clip.avi", "Root/notes.txt"]
NESTED_PHOTOS = ["Root/A/x.jpg", "Root/A/B/C/y.cr2"]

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
  getElementById: (id) => (id === 'i18n-catalog' ? { textContent: '{}' } : (elements[id] ||= element(id))),
  createElement: () => element('li'),
  querySelector: () => null,
  addEventListener() {},
  documentElement: { lang: 'en' },
};
globalThis.window = {};
globalThis.elements = elements;
globalThis.PICKS = DATA.picks;
vm.runInThisContext(DATA.i18nJs, { filename: 'i18n.js' });
vm.runInThisContext(DATA.uploadJs, { filename: 'upload.js' });
vm.runInThisContext(`
const states = PICKS.map((paths) => {
  elements.picker.files = paths.map((path) => ({ name: path.split('/').pop(), webkitRelativePath: path }));
  elements.picker.listeners.change.forEach((handler) => handler());
  return {
    status: elements.status.textContent,
    upload: !elements.start.disabled,
    clear: !elements.clear.disabled,
    selected: selectedEntries().map((entry) => entry.relPath).sort(),
  };
});
console.log(JSON.stringify(states));
`, { filename: 'driver.js' });
"""


def _pick(picks: list[list[str]]) -> list[dict]:
    data = {
        "picks": picks,
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
        "uploadJs": (STATIC / "upload.js").read_text(encoding="utf-8"),
    }
    script = HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True
    )
    return json.loads(result.stdout)


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_a_folder_with_only_subfolders_selects_every_nested_photo_with_its_full_path():
    [state] = _pick([NESTED_PICK])

    assert state == {
        "status": "2 photos selected — pick more folders or start",
        "upload": True,
        "clear": True,
        "selected": sorted(NESTED_PHOTOS),
    }


def test_picking_the_same_nested_folder_again_says_it_was_already_added():
    first, second = _pick([NESTED_PICK, NESTED_PICK])

    assert first["selected"] == sorted(NESTED_PHOTOS)
    assert second == {
        "status": "2 photos selected (folder already added) — pick more folders or start",
        "upload": True,
        "clear": True,
        "selected": sorted(NESTED_PHOTOS),
    }


def test_photos_from_nested_subfolders_keep_their_full_path_and_count_under_the_top_folder(
    client,
):
    photos = {
        "Root/A/x.jpg": jpeg_bytes(color="red"),
        "Root/A/B/C/y.jpg": jpeg_bytes(color="blue"),
    }
    start = client.post("/api/upload/start", json={"root_label": "Root"})
    upload_id = start.json()["upload_id"]
    probe = client.post(
        "/api/upload/probe",
        json={
            "upload_id": upload_id,
            "files": [{"hash": sha(data), "rel_path": path} for path, data in photos.items()],
        },
    )
    assert sorted(probe.json()["needed"]) == sorted(sha(data) for data in photos.values())
    for path, data in photos.items():
        sent = client.post(
            "/api/upload/file",
            data={"upload_id": upload_id, "rel_path": path, "content_hash": sha(data)},
            files={"file": (path.rsplit("/", 1)[-1], data, "image/jpeg")},
        )
        assert sent.status_code == 200
    assert client.post("/api/upload/finish", json={"upload_id": upload_id}).status_code == 200

    conn = client.app.state.context.conn
    stored = {row["rel_path"] for row in conn.execute("SELECT rel_path FROM photo_sources")}
    assert stored == set(photos)
    page = client.get("/upload").text
    folders = re.findall(
        r'<span class="folder-name">([^<]*)</span>\s*<span class="muted">([^<]*)</span>', page
    )
    assert folders == [("Root", "2 photos")]


def test_a_pick_selects_supported_clips_beside_photos():
    [state] = _pick([["Trip/beach.jpg", "Trip/clip.mp4", "Trip/notes.txt"]])

    assert state["upload"] is True
    assert state["selected"] == ["Trip/beach.jpg", "Trip/clip.mp4"]


def test_a_pick_selects_uppercase_clip_suffixes_at_every_depth():
    [state] = _pick([["Root/A/B/C/movie.MP4", "Root/A/clip.MOV", "Root/x.M4v"]])

    assert state["upload"] is True
    assert state["selected"] == ["Root/A/B/C/movie.MP4", "Root/A/clip.MOV", "Root/x.M4v"]


def test_a_pick_skips_unsupported_clips_and_other_files_beside_a_supported_clip():
    [state] = _pick(
        [
            [
                "Root/A/clip.mov",
                "Root/A/old.avi",
                "Root/A/b.mkv",
                "Root/A/c.webm",
                "Root/A/d.3gp",
                "Root/notes.txt",
                "Root/A/sidecar.xmp",
            ]
        ]
    )

    assert state["selected"] == ["Root/A/clip.mov"]
