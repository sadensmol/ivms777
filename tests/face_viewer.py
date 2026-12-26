"""Builders and page readers of the face viewer and the person collection in the photo
viewer (design §6, §13, §13.1), shared by their page, action and script tests."""

import html
import io
import itertools
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs

from PIL import Image

from ingest.thumbs import thumb_key
from tests.factories import add_face, add_face_group, add_photo
from tests.pages import Page

OWNER = 1
OTHER_OWNER = 2
MISSING_ID = 999_999
_hashes = itertools.count(90_000)
_VOID = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
    }
)


def conn_of(client):
    return client.app.state.context.conn


def photo(client, *, owner_id: int = OWNER, shot_at: str | None = None) -> int:
    """A photo with a grid thumbnail and a detail thumbnail, so its crops and tiles render."""
    ctx = client.app.state.context
    content_hash = f"{next(_hashes):064x}"
    photo_id = add_photo(
        ctx.conn,
        owner_id=owner_id,
        content_hash=content_hash,
        thumb_key=thumb_key(content_hash, 320),
        shot_at=shot_at,
    )
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), "gray").save(buffer, format="JPEG")
    ctx.derived.write(thumb_key(content_hash, ctx.settings.thumb_detail_px), buffer.getvalue())
    return photo_id


def group_with_faces(
    client,
    photo_ids: list[int],
    *,
    owner_id: int = OWNER,
    person_id: int | None = None,
    pinned: bool = False,
) -> tuple[int, list[int]]:
    """A face group with one face on each photo, in that order."""
    conn = conn_of(client)
    group = add_face_group(conn, owner_id=owner_id, person_id=person_id)
    faces = [
        add_face(conn, photo_id=p, group_id=group, vector=(1.0, 0.0), pinned=pinned)
        for p in photo_ids
    ]
    return group, faces


def face_row(client, face_id: int):
    return (
        conn_of(client)
        .execute("SELECT group_id, pinned, dismissed FROM faces WHERE id = ?", (face_id,))
        .fetchone()
    )


def group_person(client, group_id: int) -> int | None:
    row = (
        conn_of(client)
        .execute("SELECT person_id FROM face_groups WHERE id = ?", (group_id,))
        .fetchone()
    )
    assert row is not None, f"face group {group_id} is gone"
    return row[0]


def group_exists(client, group_id: int) -> bool:
    return (
        conn_of(client).execute("SELECT 1 FROM face_groups WHERE id = ?", (group_id,)).fetchone()
        is not None
    )


def ctx_of(query: str) -> str | None:
    """The `ctx` value of an href query string, decoded."""
    values = parse_qs(html.unescape(query)).get("ctx")
    return values[0] if values else None


def nav_link(body: str, direction: str) -> tuple[int, str | None] | None:
    """The photo leaf's prev or next link: (photo id, ctx), or None when there is none."""
    title = "Previous (←)" if direction == "prev" else "Next (→)"
    for href in Page(body).titled_links(title):
        found = re.fullmatch(r"/photo/(\d+)(?:\?(.*))?", href)
        if found:
            return int(found[1]), ctx_of(found[2] or "")
    return None


def close_href(body: str) -> str:
    return Page(body).titled_links("Back")[0]


@dataclass(frozen=True, slots=True, kw_only=True)
class Element:
    tag: str
    attrs: dict[str, str]
    within: frozenset[str]

    @property
    def classes(self) -> frozenset[str]:
        return frozenset(self.attrs.get("class", "").split())


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements: list[Element] = []
        self._open: list[tuple[str, frozenset[str]]] = []

    def _marks(self) -> frozenset[str]:
        return frozenset().union(*(marks for _, marks in self._open))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        element = Element(tag=tag, attrs=values, within=self._marks())
        self.elements.append(element)
        if tag not in _VOID:
            marks = set(element.classes)
            if "id" in values:
                marks.add(f"#{values['id']}")
            if "data-face-viewer" in values:
                marks.add("[data-face-viewer]")
            self._open.append((tag, frozenset(marks)))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append(
            Element(
                tag=tag, attrs={name: value or "" for name, value in attrs}, within=self._marks()
            )
        )

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._open) - 1, -1, -1):
            if self._open[index][0] == tag:
                del self._open[index:]
                return


def elements(body: str) -> list[Element]:
    """Every start tag of the page in order, each with the classes and ids around it."""
    collector = _Collector()
    collector.feed(body)
    return collector.elements


def viewer_faces(body: str) -> list[tuple[int, int]]:
    """(face id, photo id) of each face the page lists for the face viewer, in order."""
    return [
        (int(e.attrs["data-face-id"]), int(e.attrs["data-photo-id"]))
        for e in elements(body)
        if "face-viewer-list" in e.within
        and "data-face-id" in e.attrs
        and "data-photo-id" in e.attrs
    ]


def viewer_hosts(body: str) -> list[Element]:
    return [e for e in elements(body) if "data-face-viewer" in e.attrs]


def viewer_openers(body: str) -> list[int]:
    return [
        int(e.attrs["data-face-id"])
        for e in elements(body)
        if "face-viewer-open" in e.classes and "data-face-id" in e.attrs
    ]


def viewer_dialog_parts(body: str) -> list[Element]:
    """The elements inside `dialog#face-viewer`."""
    return [e for e in elements(body) if "#face-viewer" in e.within]


def viewer_forms(body: str) -> list[Element]:
    return [
        e
        for e in viewer_dialog_parts(body)
        if e.tag == "form" and "js-face-viewer-form" in e.classes
    ]


def form_of(forms: list[Element], action: str) -> Element | None:
    """The viewer form whose attributes name `action` (link, release or delete)."""
    return next(
        (
            form
            for form in forms
            if any(re.search(rf"\b{action}\b", value) for value in form.attrs.values())
        ),
        None,
    )
