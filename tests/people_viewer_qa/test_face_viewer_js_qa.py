"""TECH-90 AC6-AC8, AC10, AC12, AC13: the shared face viewer in the browser (design §13,
§13.1). The real person page or face-group page, its scripts and `web/static/face-viewer.js`
run under node in the DOM harness of `tests/test_photo_faces_js.py`. Every server answer the
page gets comes from the app: the test takes the action through the app first and feeds its
reply and the page after it to the harness. The tests click and press keys, then read the
viewer, the requests, the confirm questions and the navigation and history calls."""

import json
import pathlib
import subprocess

import pytest

from tests.factories import add_person
from tests.people_viewer_qa.support import conn_of, group_with_faces, photo
from tests.test_photo_faces_js import HARNESS as PHOTO_HARNESS
from tests.test_web_voices import needs_node

STATIC = pathlib.Path(__file__).resolve().parents[2] / "web" / "static"
PAGE_SCRIPTS = ("face-viewer.js", "people.js", "faces.js")
VIEWER = "#face-viewer"
START = ".face-viewer-start"
NEXT = "#face-viewer .face-viewer-next"
PREV = "#face-viewer .face-viewer-prev"
PERSON_SELECT = "#face-viewer-person"
RELEASE = "#face-viewer .face-viewer-release button"
DELETE = "#face-viewer .face-viewer-delete button"
ATTACH = "#face-viewer .face-viewer-link button"

_VIEWER_SNAPSHOT = r"""
    if (kind === 'viewer') {
      const v = document.getElementById('face-viewer');
      const text = (sel) => { const n = v && v.querySelector(sel); return n ? n.textContent : null; };
      const attr = (sel, name) => { const n = v && v.querySelector(sel); return n ? (n[name] ?? n.getAttribute(name)) : null; };
      const error = v && v.querySelector('.face-viewer-error');
      snapshots.push(v ? {
        open: v.hasAttribute('open'),
        face: v.getAttribute('data-face-id'),
        position: text('.face-viewer-position'),
        crop: attr('.face-viewer-crop', 'src'),
        photo: attr('.face-viewer-photo', 'src'),
        prevDisabled: v.querySelector('.face-viewer-prev') ? v.querySelector('.face-viewer-prev').hasAttribute('disabled') : null,
        nextDisabled: v.querySelector('.face-viewer-next') ? v.querySelector('.face-viewer-next').hasAttribute('disabled') : null,
        actions: v.querySelectorAll('.js-face-viewer-form').map((f) => f.getAttribute('action')),
        error: error && !error.hasAttribute('hidden') ? error.textContent : null,
      } : null);
      continue;
    }
    if (kind === 'nav') {"""

_SCRIPT_BY_PATH = r"""
    else if (Object.hasOwn(DATA.scripts, new URL(src, startHref).pathname)) {
      code = DATA.scripts[new URL(src, startHref).pathname];
    }"""

_REPLY_FROM_APP = r"""  requests.push({ method, path: url.pathname, fields });
  const queued = DATA.responses[method + ' ' + url.pathname];
  if (queued && queued.length) {
    const r = queued.length > 1 ? queued.shift() : queued[0];
    const body = r.status === 204 ? null : r.body;
    return new Response(body, { status: r.status, headers: { 'content-type': r.type } });
  }"""

_ESC_CLOSES_A_MODAL = r"""      const keyEvent = new Ev('keydown', { key: value, bubbles: true, cancelable: true });
      el.dispatchEvent(keyEvent);
      const modal = document.querySelector('dialog[open]');
      if (value === 'Escape' && !keyEvent.defaultPrevented && modal) {
        modal.dispatchEvent(new Ev('cancel'));
        modal.close();
        modal.dispatchEvent(new Ev('close'));
      }"""

_PATCHES = (
    (
        (
            "else if (new URL(src, startHref).pathname === '/static/photo-faces.js')"
            " { code = DATA.facesJs; }"
        ),
        _SCRIPT_BY_PATH.strip(),
    ),
    ("const requests = [];", "const requests = [];\nconst confirms = [];"),
    ("  requests.push({ method, path: url.pathname, fields });", _REPLY_FROM_APP),
    ("confirm: () => true,", "confirm: (q) => { confirms.push(String(q)); return true; },"),
    (
        "      el.dispatchEvent(new Ev('keydown', { key: value, bubbles: true, cancelable: true }));",
        _ESC_CLOSES_A_MODAL,
    ),
    ("    if (kind === 'nav') {", _VIEWER_SNAPSHOT),
    (
        "snapshots, missing, requests, nav, errors,",
        "snapshots, missing, requests, nav, errors, confirms,",
    ),
)


def _harness() -> str:
    """The photo faces harness, made to load the People scripts, answer with the app's
    replies, record confirm questions, close a modal dialog on an unhandled Esc like a
    browser, and snapshot the face viewer."""
    harness = PHOTO_HARNESS
    for old, new in _PATCHES:
        assert harness.count(old) == 1, f"the photo faces harness changed: {old!r}"
        harness = harness.replace(old, new)
    return harness


HARNESS = _harness()


def _reply(response) -> dict:
    return {
        "status": response.status_code,
        "body": response.text,
        "type": response.headers.get("content-type", "text/plain"),
    }


def _run(path: str, page: str, steps: list, responses: dict | None = None) -> dict:
    """Open `page`, served at `path`, in the node DOM and take `steps`."""
    data = {
        "path": path,
        "page": page,
        "fragments": {},
        "storage": {},
        "steps": steps,
        "responses": responses or {},
        "scripts": {
            f"/static/{name}": (STATIC / name).read_text(encoding="utf-8") for name in PAGE_SCRIPTS
        },
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
    }
    done = subprocess.run(
        ["node", "-e", HARNESS],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _page(client, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200
    return response.text


def _act(client, path: str, action: str, fields: dict | None = None) -> tuple[str, dict]:
    """Take `action` (a face POST path) through the app; the page before, and the replies the
    page will get: the action's own and the page's after it."""
    before = _page(client, path)
    post = client.post(action, data=fields or {})
    after = client.get(path)
    return before, {f"POST {action}": [_reply(post)], f"GET {path}": [_reply(after)]}


def _opener(face: int) -> str:
    return f'.face-viewer-open[data-face-id="{face}"]'


def _shows(state: dict, face: int, photo_id: int, position: str) -> bool:
    return (state["open"], state["face"], state["position"], state["crop"], state["photo"]) == (
        True,
        str(face),
        position,
        f"/faces/crop/{face}",
        f"/thumb/{photo_id}",
    )


def _stayed(out: dict) -> bool:
    nav = out["nav"]
    return (
        nav["pushes"],
        nav["replaceStates"],
        nav["replaced"],
        nav["assigned"],
        nav["formSubmits"],
        nav["backs"],
    ) == ([], [], [], [], [], 0)


def _posts(out: dict) -> list[tuple[str, dict]]:
    return [(r["path"], dict(r["fields"] or [])) for r in out["requests"] if r["method"] == "POST"]


@pytest.fixture
def ann(client) -> dict:
    """Ann's faces: two in her first group, one in her second, each on its own photo; the
    owner also has Bob."""
    conn = conn_of(client)
    person = add_person(conn, name="Ann")
    bob = add_person(conn, name="Bob")
    photos = [photo(client) for _ in range(3)]
    _, first = group_with_faces(client, photos[:2], person_id=person)
    _, second = group_with_faces(client, photos[2:], person_id=person)
    return {"path": f"/people/{person}", "bob": bob, "faces": [*first, *second], "photos": photos}


# AC6 — a crop or Go through faces opens the viewer; it steps with ‹ › and ← →.


@needs_node
def test_a_crop_opens_the_viewer_at_its_face_with_its_place(client, ann):
    faces, photos = ann["faces"], ann["photos"]

    out = _run(ann["path"], _page(client, ann["path"]), [["click", _opener(faces[1])], ["viewer"]])

    assert out["missing"] == []
    [state] = out["snapshots"]
    assert _shows(state, faces[1], photos[1], "2 / 3")
    assert all(action.startswith(f"/faces/face/{faces[1]}/") for action in state["actions"])
    assert _stayed(out)
    assert out["errors"] == []


@needs_node
def test_go_through_faces_steps_with_buttons_and_keys_and_stops_at_both_ends(client, ann):
    faces, photos = ann["faces"], ann["photos"]

    out = _run(
        ann["path"],
        _page(client, ann["path"]),
        [
            ["click", START],
            ["viewer"],
            ["click", PREV],
            ["viewer"],
            ["click", NEXT],
            ["key", None, "ArrowRight"],
            ["viewer"],
            ["click", NEXT],
            ["key", None, "ArrowRight"],
            ["viewer"],
            ["key", None, "ArrowLeft"],
            ["viewer"],
        ],
    )

    assert out["missing"] == []
    first, still_first, last, still_last, back = out["snapshots"]
    assert _shows(first, faces[0], photos[0], "1 / 3") and first["prevDisabled"]
    assert _shows(still_first, faces[0], photos[0], "1 / 3")
    assert _shows(last, faces[2], photos[2], "3 / 3") and last["nextDisabled"]
    assert _shows(still_last, faces[2], photos[2], "3 / 3")
    assert _shows(back, faces[1], photos[1], "2 / 3")
    assert _stayed(out)
    assert out["errors"] == []


# AC7 — the face-group page opens the same viewer over the group's faces.


@needs_node
def test_the_face_group_viewer_steps_through_the_groups_faces(client):
    photos = [photo(client) for _ in range(3)]
    group, faces = group_with_faces(client, photos)
    path = f"/faces/{group}"

    out = _run(
        path,
        _page(client, path),
        [
            ["click", _opener(faces[1])],
            ["viewer"],
            ["key", None, "ArrowRight"],
            ["viewer"],
        ],
    )

    assert out["missing"] == []
    opened, stepped = out["snapshots"]
    assert _shows(opened, faces[1], photos[1], "2 / 3")
    assert _shows(stepped, faces[2], photos[2], "3 / 3")
    assert _stayed(out)
    assert out["errors"] == []


# AC8 — Esc closes the viewer first, then the page; ← → do not step in a field.


def _group_of(client, face: int) -> int:
    return conn_of(client).execute("SELECT group_id FROM faces WHERE id = ?", (face,)).fetchone()[0]


@needs_node
@pytest.mark.parametrize("page", ["person", "group"])
def test_esc_closes_the_viewer_first_and_then_the_page(client, ann, page):
    path = ann["path"] if page == "person" else f"/faces/{_group_of(client, ann['faces'][0])}"

    out = _run(
        path,
        _page(client, path),
        [
            ["click", _opener(ann["faces"][0])],
            ["key", None, "Escape"],
            ["viewer"],
            ["nav"],
            ["key", None, "Escape"],
            ["nav"],
        ],
    )

    assert out["missing"] == []
    closed, after_viewer, after_page = out["snapshots"]
    assert closed["open"] is False
    assert after_viewer == {"backs": 0, "assigned": 0, "replaced": 0}
    assert after_page == {"backs": 0, "assigned": 0, "replaced": 1}
    assert [url.removeprefix("http://testserver") for url in out["nav"]["replaced"]] == ["/people"]


@needs_node
def test_the_arrow_keys_do_not_step_while_the_person_select_has_focus(client, ann):
    out = _run(
        ann["path"],
        _page(client, ann["path"]),
        [
            ["click", _opener(ann["faces"][1])],
            ["focus", PERSON_SELECT],
            ["key", PERSON_SELECT, "ArrowLeft"],
            ["key", PERSON_SELECT, "ArrowRight"],
            ["viewer"],
        ],
    )

    assert out["missing"] == []
    [state] = out["snapshots"]
    assert _shows(state, ann["faces"][1], ann["photos"][1], "2 / 3")
    assert _stayed(out)


# AC10 — Not this person in the viewer acts on the face shown only.


@needs_node
def test_not_this_person_in_the_viewer_posts_the_face_shown_and_moves_on(client, ann):
    faces, photos = ann["faces"], ann["photos"]
    before, replies = _act(client, ann["path"], f"/faces/face/{faces[0]}/release")

    out = _run(
        ann["path"], before, [["click", _opener(faces[0])], ["click", RELEASE], ["viewer"]], replies
    )

    assert out["missing"] == []
    assert [path for path, _ in _posts(out)] == [f"/faces/face/{faces[0]}/release"]
    [state] = out["snapshots"]
    assert _shows(state, faces[1], photos[1], "1 / 2")
    assert _stayed(out)
    assert out["errors"] == []


# AC12 — after an action the page part refreshes in place and the viewer keeps its place.


@needs_node
def test_delete_in_the_viewer_asks_then_refreshes_and_shows_the_face_now_at_that_place(client, ann):
    faces, photos = ann["faces"], ann["photos"]
    before, replies = _act(client, ann["path"], f"/faces/face/{faces[1]}/delete")

    out = _run(
        ann["path"], before, [["click", _opener(faces[1])], ["click", DELETE], ["viewer"]], replies
    )

    assert out["missing"] == []
    assert len(out["confirms"]) == 1
    assert [path for path, _ in _posts(out)] == [f"/faces/face/{faces[1]}/delete"]
    [state] = out["snapshots"]
    assert _shows(state, faces[2], photos[2], "2 / 2")
    assert all(action.startswith(f"/faces/face/{faces[2]}/") for action in state["actions"])
    assert _stayed(out)
    assert out["errors"] == []


@needs_node
def test_a_link_that_keeps_the_face_listed_keeps_the_viewer_on_it(client):
    bob = add_person(conn_of(client), name="Bob")
    lone_photo = photo(client)
    group, (lone,) = group_with_faces(client, [lone_photo], pinned=True)
    path = f"/faces/{group}"
    before, replies = _act(client, path, f"/faces/face/{lone}/link", {"person_id": str(bob)})

    out = _run(
        path,
        before,
        [
            ["click", _opener(lone)],
            ["fill", PERSON_SELECT, str(bob)],
            ["click", ATTACH],
            ["viewer"],
        ],
        replies,
    )

    assert out["missing"] == []
    assert _posts(out) == [(f"/faces/face/{lone}/link", {"person_id": str(bob)})]
    [state] = out["snapshots"]
    assert _shows(state, lone, lone_photo, "1 / 1")
    assert _stayed(out)
    assert out["errors"] == []


@needs_node
def test_deleting_the_only_face_of_the_person_closes_the_viewer_and_stays_on_the_page(client):
    person = add_person(conn_of(client), name="Ann")
    _, (only,) = group_with_faces(client, [photo(client)], person_id=person)
    path = f"/people/{person}"
    before, replies = _act(client, path, f"/faces/face/{only}/delete")

    out = _run(path, before, [["click", _opener(only)], ["click", DELETE], ["viewer"]], replies)

    assert out["missing"] == []
    assert [p for p, _ in _posts(out)] == [f"/faces/face/{only}/delete"]
    [state] = out["snapshots"]
    assert state["open"] is False
    assert _stayed(out)
    assert out["errors"] == []


@needs_node
def test_deleting_the_last_face_of_a_group_closes_the_group_page_up_to_people(client):
    group, (only,) = group_with_faces(client, [photo(client)], pinned=True)
    path = f"/faces/{group}"
    before, replies = _act(client, path, f"/faces/face/{only}/delete")

    out = _run(path, before, [["click", _opener(only)], ["click", DELETE], ["viewer"]], replies)

    assert out["missing"] == []
    assert replies[f"GET {path}"][0]["status"] == 404
    [state] = out["snapshots"]
    assert state["open"] is False
    assert out["nav"]["pushes"] == [] and out["nav"]["replaceStates"] == []
    assert [url.removeprefix("http://testserver") for url in out["nav"]["replaced"]] == ["/people"]
    assert out["errors"] == []


# AC13 — a refused action shows its reason in the viewer's error line and changes nothing.


@needs_node
def test_a_refused_action_shows_its_reason_in_the_viewer_error_line(client, ann):
    faces, photos = ann["faces"], ann["photos"]
    before = _page(client, ann["path"])
    conn_of(client).execute("DELETE FROM people WHERE id = ?", (ann["bob"],))
    refused = client.post(f"/faces/face/{faces[0]}/link", data={"person_id": str(ann["bob"])})
    replies = {f"POST /faces/face/{faces[0]}/link": [_reply(refused)]}

    out = _run(
        ann["path"],
        before,
        [
            ["click", _opener(faces[0])],
            ["fill", PERSON_SELECT, str(ann["bob"])],
            ["click", ATTACH],
            ["viewer"],
        ],
        replies,
    )

    assert out["missing"] == []
    assert refused.status_code == 404
    [state] = out["snapshots"]
    assert state["error"] == refused.json()["detail"]
    assert _shows(state, faces[0], photos[0], "1 / 3")
    assert [r for r in out["requests"] if r["method"] == "GET"] == []
    assert _stayed(out)
    assert out["errors"] == []
