"""The upload page (design §3.2b, §3.2c, §13): the folder pick, stage progress, the
library's folder list and its delete. The pick and end handlers of `web/static/upload.js`
run under node with the real `web/static/i18n.js` and a fake page."""

import json
import pathlib
import subprocess

import pytest
from fastapi.testclient import TestClient

import i18n
from tests.factories import add_photo
from tests.fixtures import jpeg_bytes, sha
from tests.pages import Page, visible_text
from web.app import create_app

STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
NODE_TIMEOUT_S = 30
NESTED_PICK = ["Root/A/x.jpg", "Root/A/B/C/y.cr2", "Root/A/clip.avi", "Root/notes.txt"]
NESTED_PHOTOS = ["Root/A/x.jpg", "Root/A/B/C/y.cr2"]
NO_PHOTOS = "no photos found in the chosen folder or its subfolders — {count} photos selected"
NO_PHOTOS_RU = "В выбранной папке и её подпапках нет фотографий — выбрано фотографий: {count}"
QUOTED_NAME = "Tom's trip');alert(document.cookie);//"

END_HARNESS = r"""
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


PICK_HARNESS = r"""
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
    selected: selectedEntries().map((entry) => entry.relPath).sort(),
  };
});
console.log(JSON.stringify(states));
"""


def _upload_ends(answer: int) -> dict:
    data = {
        "answer": answer,
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
        "uploadJs": (STATIC / "upload.js").read_text(encoding="utf-8"),
    }
    script = END_HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True
    )
    return json.loads(result.stdout)


def _pick(picks: list[list[str]], language: str = "en") -> list[dict]:
    data = {
        "picks": picks,
        "lang": language,
        "catalog": dict(i18n.script_catalog(language)),
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
        "uploadJs": (STATIC / "upload.js").read_text(encoding="utf-8"),
    }
    script = PICK_HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True
    )
    return json.loads(result.stdout)


def _reloaded(client, triggered: list[list[str]]) -> list[str | None]:
    """The fragment URL each `refresh` event of the upload script reloads on the served page."""
    page = Page(client.get("/upload").text)
    loaders = {f"#{e.attrs['id']}": e.attrs.get("hx-get") for e in page.elements if "id" in e.attrs}
    return sorted((loaders.get(target) for target, event in triggered if event == "refresh"),
                  key=str)


def _without_selection(state: dict) -> dict:
    return {key: value for key, value in state.items() if key != "selected"}


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def _folder_rows(html: str) -> list[tuple[str, str]]:
    """Each listed folder: the name its delete form sends and the visible text of its row."""
    rows: list[tuple[str, str]] = []
    row = None
    for element in Page(html).elements:
        if element.tag == "li":
            row = element
        elif element.tag == "input" and element.attrs.get("name") == "root_label" and row:
            rows.append((element.attrs.get("value", ""), row.text))
    return rows


def _folder_list(html: str) -> list[dict[str, str]]:
    return [e.attrs for e in Page(html).elements if e.attrs.get("hx-get") == "/upload/folders"]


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


def test_upload_page_shows_stage_progress(client):
    assert "thumbnail" in visible_text(client.get("/upload").text)


def test_progress_shows_per_stage_throughput(client):
    # Two captions finished 1s apart -> 1.0/s, rendered on the caption row.
    conn = client.app.state.context.conn
    for pid, when in ((1, "2026-01-01T00:00:00"), (2, "2026-01-01T00:00:01")):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg")
        conn.execute(
            "INSERT INTO jobs(photo_id, stage, status, updated_at)"
            " VALUES (?, 'caption', 'done', ?)",
            (pid, when),
        )
    assert "1.0/s" in visible_text(client.get("/upload/progress").text)


def test_progress_shows_slow_stage_in_seconds_never_per_minute(client):
    # A slow stage (two captions 60s apart -> 0.0167/s) must still read per SECOND —
    # never "/min" or "/hour". The label keeps decimals so it is not a bare 0.0/s.
    conn = client.app.state.context.conn
    for pid, when in ((1, "2026-01-01T00:00:00"), (2, "2026-01-01T00:01:00")):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg")
        conn.execute(
            "INSERT INTO jobs(photo_id, stage, status, updated_at)"
            " VALUES (?, 'caption', 'done', ?)",
            (pid, when),
        )
    text = visible_text(client.get("/upload/progress").text)
    assert "0.017/s" in text
    assert "/min" not in text and "/hour" not in text


def test_upload_page_remembers_the_current_folder_across_restarts(client):
    conn = client.app.state.context.conn
    # A completed upload from a folder — the persisted `uploads` row is what a
    # restart still has (the browser file picker cannot remember a selection).
    conn.execute(
        "INSERT INTO uploads(owner_id, root_label, started_at, files_sent)"
        " VALUES (1, 'Summer 2024', '2026-01-01T00:00:00', 3)"
    )
    rows = _folder_rows(client.get("/upload").text)
    assert [name for name, _ in rows] == ["Summer 2024"]
    assert "Delete from library" in rows[0][1]


def test_delete_folder_endpoint_enqueues_an_outbox_deletion(client):
    conn = client.app.state.context.conn
    conn.execute(
        "INSERT INTO uploads(owner_id, root_label, started_at, files_sent)"
        " VALUES (1, 'Old trip', '2026-01-01T00:00:00', 5)"
    )
    response = client.post(
        "/upload/folder/delete", data={"root_label": "Old trip"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert conn.execute(
        "SELECT 1 FROM folder_deletions WHERE root_label = 'Old trip'"
    ).fetchone() is not None


def test_progress_fragment_lists_failed_files_by_path(client):
    conn = client.app.state.context.conn
    photo_id = add_photo(conn, content_hash="ab" * 32, sources=("Pictures/bad.jpg",))
    conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, error, updated_at)"
        " VALUES (?, 'thumbnail', 'failed', 'cannot open', '2026-01-01T00:00:00')",
        (photo_id,),
    )
    text = visible_text(client.get("/upload/progress").text)
    assert "Pictures/bad.jpg" in text
    assert "cannot open" in text


def test_static_assets_are_served(client):
    for asset in ("/static/upload.js", "/static/hash-worker.js"):
        assert client.get(asset).status_code == 200


def test_the_upload_page_holds_the_folder_list_as_a_refreshable_fragment(client):
    folders = _folder_list(client.get("/upload").text)

    assert len(folders) == 1
    assert folders[0]["hx-trigger"] == "refresh"
    assert folders[0]["hx-swap"] == "outerHTML"


def test_the_folder_fragment_lists_a_folder_uploaded_after_the_page_loaded(client):
    assert _folder_rows(client.get("/upload/folders").text) == []

    _upload_one_photo(client, "Trip2026")
    response = client.get("/upload/folders")

    assert response.status_code == 200
    assert not Page(response.text).find_all("html")
    assert len(_folder_list(response.text)) == 1
    rows = _folder_rows(response.text)
    assert [name for name, _ in rows] == ["Trip2026"]
    assert "1 photo" in rows[0][1]


def test_an_empty_library_fragment_says_there_are_no_folders(client):
    response = client.get("/upload/folders")

    assert response.status_code == 200
    assert "No folders yet — add one below." in visible_text(response.text)


def test_a_finished_upload_reloads_the_folder_list(client):
    result = _upload_ends(200)

    assert result["ended"] is True
    assert _reloaded(client, result["triggered"]) == ["/upload/folders", "/upload/progress"]


def test_a_failed_upload_still_reloads_the_folder_list(client):
    result = _upload_ends(500)

    assert result["ended"] is True
    assert result["status"].startswith("upload failed:")
    assert _reloaded(client, result["triggered"]) == ["/upload/folders"]


@pytest.mark.parametrize("url", ["/upload", "/upload/folders"])
def test_a_folder_name_with_a_quote_never_reaches_an_inline_script_handler(client, url):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})

    handlers = [
        value
        for element in Page(client.get(url).text).elements
        for name, value in element.attrs.items()
        if name.startswith("on")
    ]

    assert [handler for handler in handlers if QUOTED_NAME in handler] == []


def test_the_delete_form_of_a_quoted_folder_name_sends_the_name_unchanged(client):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})

    assert [name for name, _ in _folder_rows(client.get("/upload/folders").text)] == [QUOTED_NAME]


def test_the_delete_button_of_a_quoted_folder_name_asks_first_with_the_name_as_data(client):
    client.post("/api/upload/start", json={"root_label": QUOTED_NAME})
    questions = [b.attrs.get("data-confirm", "") for b in Page(client.get("/upload").text).find_all("button")
                 if b.text == "Delete from library"]

    assert len(questions) == 1
    assert QUOTED_NAME in questions[0]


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
    rows = _folder_rows(client.get("/upload").text)
    assert [name for name, _ in rows] == ["Root"]
    assert "2 photos" in rows[0][1]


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


def test_folder_input_takes_a_whole_folder_without_a_type_filter(client):
    pickers = [e.attrs for e in Page(client.get("/upload").text).find_all("input", type="file")]

    assert len(pickers) == 1
    assert "webkitdirectory" in pickers[0]
    assert "accept" not in pickers[0]


def test_a_folder_whose_subfolder_holds_only_a_video_says_no_photos_were_found():
    [state] = _pick([["Root/A/clip.avi"]])

    assert _without_selection(state) == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_non_photo_files_at_every_depth_are_skipped_and_reported():
    [state] = _pick(
        [
            [
                "Root/A/notes.txt",
                "Root/A/B/sidecar.xmp",
                "Root/A/B/C/movie.MKV",
                "Root/A/B/C/clip.avi",
            ]
        ]
    )

    assert _without_selection(state) == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_a_pick_with_no_files_says_no_photos_and_leaves_upload_off():
    [state] = _pick([[]])

    assert _without_selection(state) == {"status": NO_PHOTOS.format(count=0), "upload": False, "clear": False}


def test_a_pick_with_no_files_after_a_selection_keeps_upload_on():
    first, second = _pick([["Root/A/x.jpg", "Root/A/B/C/y.cr2"], []])

    assert first["upload"] is True
    assert _without_selection(second) == {
        "status": NO_PHOTOS.format(count=2), "upload": True, "clear": True,
    }


def test_the_russian_page_says_no_photos_were_found_in_russian():
    [state] = _pick([["Root/A/clip.avi"]], language="ru")

    assert state["status"] == NO_PHOTOS_RU.format(count=0)


def test_a_pick_of_only_a_video_of_an_added_folder_is_not_reported_as_already_added():
    first, second = _pick([["Root/A/x.jpg", "Root/A/B/C/y.cr2"], ["Root/A/clip.avi"]])

    assert first["upload"] is True
    assert _without_selection(second) == {
        "status": NO_PHOTOS.format(count=2), "upload": True, "clear": True,
    }
