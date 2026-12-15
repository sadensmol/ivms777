"""TECH-90 AC6, AC7, AC9-AC11, AC14: the person page and the face-group page render the one
shared face viewer over the faces they cover, with its Link, Not this person and Delete face
forms, in the owner's UI language (design §13, §13.1). Stepping, keys and refresh run in the
browser and are the owner's manual check."""

import re

from tests.factories import add_person
from tests.i18n_qa.support import has_cyrillic, main, store_language, visible_text
from tests.people_viewer_qa.support import (
    OTHER_OWNER,
    conn_of,
    elements,
    form_of,
    group_with_faces,
    photo,
    viewer_dialog_parts,
    viewer_faces,
    viewer_forms,
    viewer_hosts,
    viewer_openers,
)

VIEWER_SCRIPT = "/static/face-viewer.js"
MORE_THAN_FOUR_CROPS = 6
VIEWER_TEXTS = ("Go through faces", "Not this person", "Delete face")


def _photos(client, count: int) -> list[int]:
    return [photo(client) for _ in range(count)]


def _has_start(body: str) -> bool:
    return any("face-viewer-start" in e.classes for e in elements(body))


def _dialog_count(body: str) -> int:
    return len(
        [e for e in elements(body) if e.tag == "dialog" and e.attrs.get("id") == "face-viewer"]
    )


# AC6 — the person page opens the viewer over every face of the person.


def test_the_person_page_lists_every_face_of_the_person_for_the_viewer(client):
    ann = add_person(conn_of(client), name="Ann")
    first_photos, second_photos = _photos(client, 2), _photos(client, 1)
    _, first_faces = group_with_faces(client, first_photos, person_id=ann)
    _, second_faces = group_with_faces(client, second_photos, person_id=ann)

    body = client.get(f"/people/{ann}").text

    assert viewer_faces(body) == list(
        zip([*first_faces, *second_faces], [*first_photos, *second_photos], strict=True)
    )
    assert len(viewer_hosts(body)) == 1
    assert _dialog_count(body) == 1
    assert _has_start(body)
    assert first_faces[0] in viewer_openers(body)
    assert set(viewer_openers(body)) <= {*first_faces, *second_faces}


def test_the_person_page_viewer_lists_faces_beyond_the_four_crops_shown(client):
    ann = add_person(conn_of(client), name="Ann")
    photos = _photos(client, MORE_THAN_FOUR_CROPS)
    _, faces = group_with_faces(client, photos, person_id=ann)

    body = client.get(f"/people/{ann}").text

    assert viewer_faces(body) == list(zip(faces, photos, strict=True))


# AC7 — the face-group page opens the same viewer over the group's faces.


def test_the_face_group_page_opens_the_same_viewer_over_its_faces(client):
    photos = _photos(client, 3)
    group, faces = group_with_faces(client, photos)

    body = client.get(f"/faces/{group}").text

    assert viewer_faces(body) == list(zip(faces, photos, strict=True))
    assert len(viewer_hosts(body)) == 1
    assert _dialog_count(body) == 1
    assert VIEWER_SCRIPT in body
    assert set(viewer_openers(body)) == set(faces)


def test_the_face_group_page_viewer_lists_only_that_groups_faces(client):
    ann = add_person(conn_of(client), name="Ann")
    shown_photos = _photos(client, 2)
    group, faces = group_with_faces(client, shown_photos, person_id=ann)
    group_with_faces(client, _photos(client, 2), person_id=ann)

    body = client.get(f"/faces/{group}").text

    assert viewer_faces(body) == list(zip(faces, shown_photos, strict=True))


# AC9 — the Link select lists the owner's people except the person the face belongs to now.


def test_the_link_select_lists_the_owners_people_except_the_current_person(client):
    conn = conn_of(client)
    ann, bob = add_person(conn, name="Ann"), add_person(conn, name="Bob")
    zed = add_person(conn, owner_id=OTHER_OWNER, name="Zed")
    group_with_faces(client, _photos(client, 2), person_id=ann)

    body = client.get(f"/people/{ann}").text

    link = form_of(viewer_forms(body), "link")
    options = {e.attrs.get("value") for e in viewer_dialog_parts(body) if e.tag == "option"}
    assert link is not None
    assert str(bob) in options
    assert str(ann) not in options and str(zed) not in options


# AC10 — the person page viewer offers Not this person.


def test_the_person_page_viewer_offers_not_this_person(client):
    ann = add_person(conn_of(client), name="Ann")
    group_with_faces(client, _photos(client, 2), person_id=ann)

    body = client.get(f"/people/{ann}").text

    assert form_of(viewer_forms(body), "release") is not None


# AC11 — Delete face asks for confirmation.


def test_delete_face_asks_for_confirmation(client):
    ann = add_person(conn_of(client), name="Ann")
    group_with_faces(client, _photos(client, 2), person_id=ann)

    body = client.get(f"/people/{ann}").text

    delete = form_of(viewer_forms(body), "delete")
    assert delete is not None
    assert delete.attrs.get("data-confirm")


# AC14 — with Russian chosen, the viewer speaks Russian.


def test_the_face_viewer_is_in_russian_when_russian_is_chosen(client):
    store_language(client, "ru")
    ann = add_person(conn_of(client), name="Анна")
    group_with_faces(client, _photos(client, 2), person_id=ann)

    body = client.get(f"/people/{ann}").text

    delete = form_of(viewer_forms(body), "delete")
    page = visible_text(main(body))
    assert delete is not None and has_cyrillic(delete.attrs.get("data-confirm", ""))
    assert [text for text in VIEWER_TEXTS if re.search(re.escape(text), page)] == []
