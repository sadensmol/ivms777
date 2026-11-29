"""The faces layer of the photo page (design §13 `/photo/{id}`, §13.1): `GET /photo/{id}/faces`
answers one box per face with its name or an Add to person form; the two POSTs name a face by
attaching its group to a person. Every lookup is scoped to the owner and to the photo."""

import itertools
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from feed.saved_voices import create_voice
from tests.factories import add_face, add_face_group, add_person, add_photo
from web.app import create_app

OWNER = 1
OTHER_OWNER = 2
MISSING_ID = 999_999
VECTOR = (1.0, 0.0)
LEFT_BOX = (0.125, 0.25, 0.375, 0.5)
RIGHT_BOX = (0.5, 0.125, 0.25, 0.375)
FULL_BOX = (0.0, 0.0, 1.0, 1.0)
NAME_MAX = 80
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}
_hashes = itertools.count(30_000)


@dataclass
class Node:
    tag: str
    attrs: dict[str, str]
    children: list["Node | str"] = field(default_factory=list)

    def text(self) -> str:
        return " ".join(
            " ".join((c if isinstance(c, str) else c.text()).split()) for c in self.children
        ).strip()

    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()

    def find_all(self, match) -> list["Node"]:
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if match(child):
                    found.append(child)
                found.extend(child.find_all(match))
        return found


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root", {})
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag):
        for depth in range(len(self.stack) - 1, 0, -1):
            if self.stack[depth].tag == tag:
                del self.stack[depth:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _tree(html: str) -> Node:
    parser = _Tree()
    parser.feed(html)
    return parser.root


def _boxes(html: str) -> dict[int, Node]:
    return {
        int(node.attrs["data-face-id"]): node
        for node in _tree(html).find_all(
            lambda n: "data-face-id" in n.attrs and "face-box" in n.classes())
    }


def _box(html: str, face: int) -> Node:
    boxes = _boxes(html)
    assert face in boxes, f"no box for face {face}"
    return boxes[face]


def _by_id(html: str, element_id: str) -> Node | None:
    found = _tree(html).find_all(lambda n: n.attrs.get("id") == element_id)
    return found[0] if found else None


def _label(box: Node) -> str | None:
    labels = box.find_all(lambda n: "face-label" in n.classes())
    return labels[0].text() if labels else None


def _mentions(box: Node, words: str) -> bool:
    """The words are shown in the box: as text, or as a field's placeholder or label."""
    shown = [box.text()] + [n.attrs.get(a, "") for n in box.find_all(lambda n: True)
                            for a in ("placeholder", "aria-label", "title", "value")]
    return any(words in text for text in shown)


def _buttons(box: Node) -> list[str]:
    return [n.text() or n.attrs.get("value", "") for n in box.find_all(
        lambda n: n.tag == "button" or (n.tag == "input" and n.attrs.get("type") == "submit"))]


def _options(box: Node) -> list[tuple[str, str]]:
    return [(o.attrs.get("value", ""), o.text())
            for select in box.find_all(lambda n: n.tag == "select")
            for o in select.find_all(lambda n: n.tag == "option") if o.attrs.get("value")]


def _placement(box: Node) -> dict[str, float]:
    style = box.attrs.get("style", "")
    return {key: float(value)
            for key, value in re.findall(r"(left|top|width|height)\s*:\s*([\d.]+)%", style)}


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def _photo(client, *, owner_id: int = OWNER) -> int:
    return add_photo(_conn(client), owner_id=owner_id, content_hash=f"{next(_hashes):064x}")


def _face(client, photo: int, group: int | None, box=LEFT_BOX) -> int:
    return add_face(_conn(client), photo_id=photo, group_id=group, vector=VECTOR, box=box)


def _person_of(client, group: int) -> int | None:
    return _conn(client).execute(
        "SELECT person_id FROM face_groups WHERE id = ?", (group,)).fetchone()[0]


def _group_of(client, face: int) -> int | None:
    return _conn(client).execute(
        "SELECT group_id FROM faces WHERE id = ?", (face,)).fetchone()[0]


def _people(client) -> list[tuple[int, str]]:
    return [tuple(r) for r in _conn(client).execute(
        "SELECT owner_id, name FROM people ORDER BY id")]


def _voices(client) -> list[tuple[int, str]]:
    return [tuple(r) for r in _conn(client).execute(
        "SELECT owner_id, name FROM saved_voices ORDER BY id")]


def _assert_layer(response, status: int = 200) -> str:
    assert response.status_code == status, response.text
    return response.text


# AC1 — the fragment: one box per face, placed by its stored box, and the toggle.

def test_the_faces_layer_places_one_box_per_face_and_counts_them(client):
    photo = _photo(client)
    left = _face(client, photo, add_face_group(_conn(client)), LEFT_BOX)
    right = _face(client, photo, add_face_group(_conn(client)), RIGHT_BOX)
    _face(client, _photo(client), add_face_group(_conn(client)))

    body = _assert_layer(client.get(f"/photo/{photo}/faces"))

    boxes = _boxes(body)
    assert set(boxes) == {left, right}
    assert _placement(boxes[left]) == pytest.approx(
        {"left": 12.5, "top": 25.0, "width": 37.5, "height": 50.0})
    assert _placement(boxes[right]) == pytest.approx(
        {"left": 50.0, "top": 12.5, "width": 25.0, "height": 37.5})
    toggle = _by_id(body, "faces-toggle")
    assert toggle is not None
    assert "Faces (2)" in toggle.text()


def test_a_face_that_fills_the_photo_gets_a_full_size_box(client):
    photo = _photo(client)
    face = _face(client, photo, add_face_group(_conn(client)), FULL_BOX)

    box = _box(_assert_layer(client.get(f"/photo/{photo}/faces")), face)

    assert _placement(box) == pytest.approx(
        {"left": 0.0, "top": 0.0, "width": 100.0, "height": 100.0})


def test_a_photo_with_no_face_gets_an_empty_layer_with_no_box_and_no_button(client):
    photo = _photo(client)
    _face(client, _photo(client), add_face_group(_conn(client)))

    body = _assert_layer(client.get(f"/photo/{photo}/faces"))

    assert _by_id(body, "photo-faces") is not None
    assert _boxes(body) == {}
    assert _by_id(body, "faces-toggle") is None
    assert "Faces (" not in body


@pytest.mark.parametrize("whose", ["missing", "other-owner"])
def test_the_faces_layer_of_a_photo_the_owner_does_not_hold_is_404(client, whose):
    photo = MISSING_ID
    if whose == "other-owner":
        photo = _photo(client, owner_id=OTHER_OWNER)
        _face(client, photo, add_face_group(_conn(client), owner_id=OTHER_OWNER))

    assert client.get(f"/photo/{photo}/faces").status_code == 404


# AC2 — a known face shows its person's current name, as plain text.

def test_a_known_face_shows_the_current_name_of_its_person_never_a_voice_or_a_link(client):
    conn = _conn(client)
    ann = add_person(conn, name="Ann")
    create_voice(conn, OWNER, "Grandma's voice", person_id=ann)
    conn.execute("UPDATE people SET name = 'Anna' WHERE id = ?", (ann,))
    photo = _photo(client)
    face = _face(client, photo, add_face_group(conn, person_id=ann))

    body = _assert_layer(client.get(f"/photo/{photo}/faces"))

    assert _label(_box(body, face)) == "Anna"
    assert "Grandma's voice" not in body
    assert re.search(r'href="/(people|faces|voices)/', body) is None


def test_a_person_name_with_markup_shows_as_plain_text(client):
    conn = _conn(client)
    bold = add_person(conn, name="<b>Bo</b>")
    photo = _photo(client)
    face = _face(client, photo, add_face_group(conn, person_id=bold))

    body = _assert_layer(client.get(f"/photo/{photo}/faces"))

    assert _label(_box(body, face)) == "<b>Bo</b>"
    assert "<b>Bo</b>" not in body


# AC3 — an unknown face offers Add to person: Attach to one of the owner's people, or Create.

def test_an_unknown_face_offers_the_owner_people_and_a_new_person(client):
    conn = _conn(client)
    bob = add_person(conn, name="Bob")
    ann = add_person(conn, name="Ann")
    add_person(conn, owner_id=OTHER_OWNER, name="Zed")
    photo = _photo(client)
    face = _face(client, photo, add_face_group(conn))

    box = _box(_assert_layer(client.get(f"/photo/{photo}/faces")), face)

    assert _label(box) is None
    assert _mentions(box, "Add to person")
    assert _options(box) == [(str(ann), "Ann"), (str(bob), "Bob")]
    assert _mentions(box, "New person")
    assert box.find_all(lambda n: n.tag == "input" and n.attrs.get("name") == "name")
    assert {"Attach", "Create"} <= set(_buttons(box))
    assert box.find_all(lambda n: "js-photo-face-form" in n.classes())


def test_an_owner_with_no_people_gets_no_select_but_can_create_one(client):
    add_person(_conn(client), owner_id=OTHER_OWNER, name="Zed")
    photo = _photo(client)
    face = _face(client, photo, add_face_group(_conn(client)))

    box = _box(_assert_layer(client.get(f"/photo/{photo}/faces")), face)

    assert _mentions(box, "Add to person")
    assert not box.find_all(lambda n: n.tag == "select")
    assert "Zed" not in box.text()
    assert box.find_all(lambda n: n.tag == "input" and n.attrs.get("name") == "name")
    assert "Create" in _buttons(box)


# AC4 — Attach names every face of the group on this photo and updates the People line.

def test_attach_names_the_whole_group_on_the_photo_and_the_people_line(client):
    conn = _conn(client)
    ann = add_person(conn, name="Ann")
    photo = _photo(client)
    group = add_face_group(conn)
    first = _face(client, photo, group, LEFT_BOX)
    twin = _face(client, photo, group, RIGHT_BOX)
    _face(client, _photo(client), group)
    stranger = _face(client, photo, add_face_group(conn), FULL_BOX)
    assert f'href="/faces/{group}"' in client.get("/people").text

    body = _assert_layer(
        client.post(f"/photo/{photo}/faces/{first}/assign", data={"person_id": ann}))

    assert _label(_box(body, first)) == "Ann"
    assert _label(_box(body, twin)) == "Ann"
    assert _label(_box(body, stranger)) is None
    people_line = _by_id(body, "photo-people")
    assert people_line is not None
    assert "Ann" in people_line.text()
    assert _person_of(client, group) == ann
    assert f'href="/faces/{group}"' not in client.get("/people").text


# AC5 — Create makes one person (never a voice) and attaches the group; bad names are refused.

def test_create_makes_one_person_and_names_the_face(client):
    conn = _conn(client)
    photo = _photo(client)
    group = add_face_group(conn)
    face = _face(client, photo, group)

    body = _assert_layer(
        client.post(f"/photo/{photo}/faces/{face}/person", data={"name": "Grandma"}))

    assert _people(client) == [(OWNER, "Grandma")]
    assert _voices(client) == []
    grandma = conn.execute("SELECT id FROM people WHERE name = 'Grandma'").fetchone()[0]
    assert _person_of(client, group) == grandma
    assert _label(_box(body, face)) == "Grandma"
    people_line = _by_id(body, "photo-people")
    assert people_line is not None
    assert "Grandma" in people_line.text()


def test_create_accepts_a_name_of_the_maximum_length(client):
    photo = _photo(client)
    group = add_face_group(_conn(client))
    face = _face(client, photo, group)
    longest = "N" * NAME_MAX

    _assert_layer(client.post(f"/photo/{photo}/faces/{face}/person", data={"name": longest}))

    assert _people(client) == [(OWNER, longest)]
    assert _person_of(client, group) is not None


@pytest.mark.parametrize(("name", "status"), [
    pytest.param("", 400, id="empty"),
    pytest.param("   ", 400, id="blank"),
    pytest.param("N" * (NAME_MAX + 1), 400, id="too-long"),
    pytest.param("ann", 409, id="taken-other-case"),
])
def test_create_refuses_a_bad_name_with_its_reason_and_writes_nothing(client, name, status):
    conn = _conn(client)
    add_person(conn, name="Ann")
    photo = _photo(client)
    group = add_face_group(conn)
    face = _face(client, photo, group)

    response = client.post(f"/photo/{photo}/faces/{face}/person", data={"name": name})

    assert response.status_code == status
    detail = response.json()["detail"]
    assert isinstance(detail, str) and detail.strip()
    assert _people(client) == [(OWNER, "Ann")]
    assert _voices(client) == []
    assert _person_of(client, group) is None


# AC6 — a face, photo or person the owner does not hold on this photo is 404, and nothing changes.

@dataclass(frozen=True)
class World:
    photo: int
    face: int
    group: int
    other_photo_face: int
    foreign_photo: int
    foreign_face: int
    foreign_group: int
    ann: int
    foreign_person: int


@pytest.fixture
def world(client) -> World:
    conn = _conn(client)
    photo = _photo(client)
    group = add_face_group(conn)
    foreign_photo = _photo(client, owner_id=OTHER_OWNER)
    foreign_group = add_face_group(conn, owner_id=OTHER_OWNER)
    return World(
        photo=photo,
        face=_face(client, photo, group),
        group=group,
        other_photo_face=_face(client, _photo(client), group),
        foreign_photo=foreign_photo,
        foreign_face=_face(client, foreign_photo, foreign_group),
        foreign_group=foreign_group,
        ann=add_person(conn, name="Ann"),
        foreign_person=add_person(conn, owner_id=OTHER_OWNER, name="Zed"),
    )


_FACE_CASES = {
    "face-of-another-photo": lambda w: (w.photo, w.other_photo_face),
    "missing-face": lambda w: (w.photo, MISSING_ID),
    "foreign-face-on-own-photo": lambda w: (w.photo, w.foreign_face),
    "foreign-photo": lambda w: (w.foreign_photo, w.foreign_face),
    "missing-photo": lambda w: (MISSING_ID, w.face),
}


def _nothing_changed(client, world: World) -> None:
    assert _person_of(client, world.group) is None
    assert _person_of(client, world.foreign_group) is None
    assert _people(client) == [(OWNER, "Ann"), (OTHER_OWNER, "Zed")]


@pytest.mark.parametrize("case", list(_FACE_CASES))
def test_attach_to_a_face_the_photo_does_not_hold_is_404(client, world, case):
    photo, face = _FACE_CASES[case](world)

    response = client.post(f"/photo/{photo}/faces/{face}/assign", data={"person_id": world.ann})

    assert response.status_code == 404
    _nothing_changed(client, world)


@pytest.mark.parametrize("case", list(_FACE_CASES))
def test_create_for_a_face_the_photo_does_not_hold_is_404(client, world, case):
    photo, face = _FACE_CASES[case](world)

    response = client.post(f"/photo/{photo}/faces/{face}/person", data={"name": "Grandma"})

    assert response.status_code == 404
    _nothing_changed(client, world)


@pytest.mark.parametrize("person", ["missing", "foreign"])
def test_attach_to_a_person_the_owner_does_not_hold_is_404(client, world, person):
    person_id = MISSING_ID if person == "missing" else world.foreign_person

    response = client.post(f"/photo/{world.photo}/faces/{world.face}/assign",
                           data={"person_id": person_id})

    assert response.status_code == 404
    _nothing_changed(client, world)


# AC7 — a face with no group gets a group of its own; no other face changes.

def test_attach_gives_a_face_with_no_group_its_own_group(client):
    conn = _conn(client)
    ann = add_person(conn, name="Ann")
    photo = _photo(client)
    lone = _face(client, photo, None, LEFT_BOX)
    other_lone = _face(client, photo, None, RIGHT_BOX)
    grouped_group = add_face_group(conn)
    grouped = _face(client, photo, grouped_group, FULL_BOX)

    body = _assert_layer(
        client.post(f"/photo/{photo}/faces/{lone}/assign", data={"person_id": ann}))

    new_group = _group_of(client, lone)
    assert new_group is not None
    assert new_group != grouped_group
    assert tuple(conn.execute("SELECT owner_id, person_id FROM face_groups WHERE id = ?",
                              (new_group,)).fetchone()) == (OWNER, ann)
    assert conn.execute("SELECT COUNT(*) FROM faces WHERE group_id = ?",
                        (new_group,)).fetchone()[0] == 1
    assert _group_of(client, other_lone) is None
    assert _group_of(client, grouped) == grouped_group
    assert _person_of(client, grouped_group) is None
    assert _label(_box(body, lone)) == "Ann"


# AC8 — the form warns that naming one face names its whole group.

def test_the_form_of_a_face_in_a_larger_group_says_it_names_all_of_them(client):
    photo = _photo(client)
    group = add_face_group(_conn(client))
    face = _face(client, photo, group)
    _face(client, _photo(client), group)
    _face(client, _photo(client), group)

    box = _box(_assert_layer(client.get(f"/photo/{photo}/faces")), face)

    assert "This names all 3 faces of this group." in box.text()


@pytest.mark.parametrize("grouped", [
    pytest.param(True, id="one-face-group"),
    pytest.param(False, id="no-group"),
])
def test_the_form_of_a_face_alone_in_its_group_has_no_group_line(client, grouped):
    photo = _photo(client)
    face = _face(client, photo, add_face_group(_conn(client)) if grouped else None)

    box = _box(_assert_layer(client.get(f"/photo/{photo}/faces")), face)

    assert _mentions(box, "Add to person")
    assert "This names all" not in box.text()


# AC11 — every photo page loads the layer, whatever collection opened it.

@pytest.fixture
def collections(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-1{pid}T10:00:00")
    replace_memories(conn, OWNER, [
        Memory("Beach day", "An afternoon by the water.", [1, 2, 3], "sig"),
    ])
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("query", [
    pytest.param("", id="no-ctx"),
    pytest.param("?ctx=library", id="library"),
    pytest.param("?ctx=library&date_from=2025-07-01&sort=shot_at", id="library-filtered"),
    pytest.param("?ctx=album:memories::memory-0", id="album-memory"),
    pytest.param("?ctx=similar:1", id="similar"),
    pytest.param("?ctx=chat", id="chat"),
    pytest.param("?ctx=chat-memory:memory-0", id="chat-memory"),
])
def test_every_photo_page_loads_the_faces_layer(collections, query):
    response = collections.get(f"/photo/2{query}")

    assert response.status_code == 200
    body = response.text
    assert re.search(r'<script[^>]*src="/static/photo-faces\.js[^"]*"', body)
    assert re.search(r'class="[^"]*\bphoto-frame\b', body)
