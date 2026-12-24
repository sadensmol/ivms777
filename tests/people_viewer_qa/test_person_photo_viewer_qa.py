"""TECH-90 AC1-AC5: the person page is the grid of its photos. Each thumbnail opens the
general photo viewer in the collection `ctx=person:<id>`, which pages only through the
person's photos, newest shot first, and closes back to the person page (design §13, §13.1)."""

import re
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from tests.factories import add_person
from tests.people_viewer_qa.support import (
    MISSING_ID,
    OTHER_OWNER,
    close_href,
    conn_of,
    ctx_of,
    elements,
    group_with_faces,
    nav_link,
    photo,
)

NEWEST = "2025-03-01T10:00:00"
MIDDLE = "2025-02-01T10:00:00"
OLDEST = "2025-01-01T10:00:00"
LIBRARY_NEWER = "2025-04-01T10:00:00"
LIBRARY_BETWEEN = "2025-02-15T10:00:00"
LIBRARY_OLDER = "2024-12-01T10:00:00"


@dataclass(frozen=True, slots=True, kw_only=True)
class Ann:
    """Ann's three photos, newest shot first, among library photos without her."""

    person: int
    newest: int
    middle: int
    oldest: int


@pytest.fixture
def ann(client: TestClient) -> Ann:
    photo(client, shot_at=LIBRARY_NEWER)
    oldest = photo(client, shot_at=OLDEST)
    newest = photo(client, shot_at=NEWEST)
    photo(client, shot_at=LIBRARY_BETWEEN)
    middle = photo(client, shot_at=MIDDLE)
    photo(client, shot_at=LIBRARY_OLDER)
    person = add_person(conn_of(client), name="Ann")
    group_with_faces(client, [oldest, newest, middle], person_id=person)
    return Ann(person=person, newest=newest, middle=middle, oldest=oldest)


def _person_ctx(person: int) -> str:
    return f"person:{person}"


def _leaf(client: TestClient, photo_id: int, person: int) -> str:
    response = client.get(f"/photo/{photo_id}?ctx={_person_ctx(person)}")
    assert response.status_code == 200
    return response.text


def _person_photo_links(body: str) -> list[tuple[int, str | None]]:
    """Each photo link of the person page's photos section, in page order, with its ctx."""
    links = []
    for element in elements(body):
        found = re.fullmatch(r"/photo/(\d+)(?:\?(.*))?", element.attrs.get("href", ""))
        if element.tag == "a" and "person-photos" in element.within and found:
            links.append((int(found[1]), ctx_of(found[2] or "")))
    return links


def _title(body: str, title: str) -> bool:
    return f"In</span> <strong>{title}</strong>" in body


# AC1 — each person photo is a plain link into the person collection, in page order.


def test_each_person_photo_links_to_the_photo_viewer_in_the_person_collection(client, ann):
    body = client.get(f"/people/{ann.person}").text

    expected = [(p, _person_ctx(ann.person)) for p in (ann.newest, ann.middle, ann.oldest)]
    assert _person_photo_links(body) == expected


def test_a_person_photo_with_no_shot_time_is_linked_last(client):
    undated = photo(client)
    dated = photo(client, shot_at=OLDEST)
    person = add_person(conn_of(client), name="Bob")
    group_with_faces(client, [undated, dated], person_id=person)

    body = client.get(f"/people/{person}").text

    assert _person_photo_links(body) == [
        (dated, _person_ctx(person)),
        (undated, _person_ctx(person)),
    ]


# AC2 — the leaf shows the person's name as the collection title and its place N / M.


def test_a_person_photo_shows_the_person_as_its_collection_and_its_place(client, ann):
    body = _leaf(client, ann.middle, ann.person)

    assert _title(body, "Ann")
    assert "2 / 3" in body


def test_a_photo_with_two_faces_of_the_person_counts_once(client):
    shared = photo(client, shot_at=NEWEST)
    single = photo(client, shot_at=OLDEST)
    person = add_person(conn_of(client), name="Cid")
    group_with_faces(client, [shared, single], person_id=person)
    group_with_faces(client, [shared], person_id=person)

    body = _leaf(client, single, person)

    assert _title(body, "Cid")
    assert "2 / 2" in body


# AC3 — prev/next step only through the person's photos and carry the ctx.


def test_prev_and_next_step_through_the_person_photos_with_the_person_ctx(client, ann):
    body = _leaf(client, ann.middle, ann.person)

    assert nav_link(body, "prev") == (ann.newest, _person_ctx(ann.person))
    assert nav_link(body, "next") == (ann.oldest, _person_ctx(ann.person))


def test_the_first_person_photo_has_no_prev_and_the_last_no_next(client, ann):
    first = _leaf(client, ann.newest, ann.person)
    last = _leaf(client, ann.oldest, ann.person)

    assert nav_link(first, "prev") is None
    assert nav_link(first, "next") == (ann.middle, _person_ctx(ann.person))
    assert nav_link(last, "prev") == (ann.middle, _person_ctx(ann.person))
    assert nav_link(last, "next") is None


# AC4 — close goes up one level to the person page: history.back(), the page as fallback.


def test_close_on_a_person_photo_goes_back_to_the_person_page(client, ann):
    body = _leaf(client, ann.middle, ann.person)

    assert close_href(body) == f"/people/{ann.person}"
    assert "var ivmsCloseReplaces = false;" in body


# AC5 — a person ctx that names no own person on the photo is a plain library leaf.


def test_a_person_ctx_of_the_owners_person_on_the_photo_is_not_a_library_leaf(client, ann):
    body = _leaf(client, ann.middle, ann.person)

    assert not _title(body, "Library")
    assert close_href(body) != "/library"


@pytest.mark.parametrize("case", ["foreign-person", "missing-person", "photo-not-of-person"])
def test_a_person_ctx_naming_no_own_person_on_the_photo_falls_back_to_the_library(
    client, ann, case
):
    other = add_person(conn_of(client), owner_id=OTHER_OWNER, name="Zed")
    stranger_photo = photo(client, shot_at=MIDDLE)
    target_photo, person = {
        "foreign-person": (ann.middle, other),
        "missing-person": (ann.middle, MISSING_ID),
        "photo-not-of-person": (stranger_photo, ann.person),
    }[case]
    resolved = _leaf(client, ann.middle, ann.person)

    body = _leaf(client, target_photo, person)

    assert _title(resolved, "Ann"), "the person ctx of Ann's own photo must resolve"
    assert _title(body, "Library")
    assert close_href(body) == "/library"
    assert "Zed" not in body
    assert "ctx=person" not in body


@pytest.mark.parametrize("person", ["9" * 40, str(2**63)], ids=["forty-digits", "above-int64"])
def test_a_person_ctx_id_past_the_sqlite_integer_range_falls_back_to_the_library(
    client, ann, person
):
    # An id past SQLite's 64-bit integer raised OverflowError, so the photo page answered 500.
    response = TestClient(client.app, raise_server_exceptions=False).get(
        f"/photo/{ann.middle}?ctx=person:{person}"
    )

    assert response.status_code == 200, response.status_code
    assert _title(response.text, "Library")
    assert close_href(response.text) == "/library"
    assert "ctx=person" not in response.text
