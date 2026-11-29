"""Reading and naming the faces of one photo (design §6, §13 `/photo/{id}`): `photo_faces` lists
them left to right with their group and person; `assign_face` and `create_person_for_face` name
a face by its group, and a face with no group gets a group of its own."""

import pytest

from ingest.people import (
    PersonNameTaken,
    PhotoFace,
    assign_face,
    create_person_for_face,
    photo_faces,
)
from tests.factories import add_face, add_face_group, add_person, add_photo

OWNER = 1
VECTOR = (1.0, 0.0)
LEFT_BOX = (0.125, 0.25, 0.25, 0.25)
RIGHT_BOX = (0.5, 0.125, 0.375, 0.5)


def _people(conn) -> list[tuple[int, str]]:
    return [tuple(r) for r in conn.execute("SELECT owner_id, name FROM people ORDER BY id")]


def test_photo_faces_lists_the_faces_left_to_right_with_their_group_and_person(conn):
    ann = add_person(conn, name="Ann")
    photo = add_photo(conn, content_hash="a" * 64)
    named = add_face_group(conn, person_id=ann)
    unnamed = add_face_group(conn)
    right = add_face(conn, photo_id=photo, group_id=named, vector=VECTOR, box=RIGHT_BOX)
    left = add_face(conn, photo_id=photo, group_id=unnamed, vector=VECTOR, box=LEFT_BOX)
    left_twin = add_face(conn, photo_id=photo, group_id=None, vector=VECTOR, box=LEFT_BOX)
    elsewhere = add_photo(conn, content_hash="b" * 64)
    add_face(conn, photo_id=elsewhere, group_id=unnamed, vector=VECTOR)

    faces = photo_faces(conn, OWNER, photo)

    assert [face.id for face in faces] == [left, left_twin, right]
    by_id = {face.id: face for face in faces}
    assert by_id[left] == PhotoFace(id=left, box=LEFT_BOX, group_id=unnamed, group_size=2,
                                    person_id=None, person_name=None)
    assert by_id[right] == PhotoFace(id=right, box=RIGHT_BOX, group_id=named, group_size=1,
                                     person_id=ann, person_name="Ann")
    lone = by_id[left_twin]
    assert (lone.box, lone.group_id, lone.person_id, lone.person_name) == (
        LEFT_BOX, None, None, None)


def test_assign_face_gives_a_face_with_no_group_its_own_named_group(conn):
    ann = add_person(conn, name="Ann")
    photo = add_photo(conn, content_hash="c" * 64)
    lone = add_face(conn, photo_id=photo, group_id=None, vector=VECTOR, box=LEFT_BOX)
    other = add_face(conn, photo_id=photo, group_id=None, vector=VECTOR, box=RIGHT_BOX)

    named = assign_face(conn, OWNER, photo, lone, ann)

    assert named is not None
    assert named.id == lone
    assert named.group_id is not None
    assert (named.group_size, named.person_id, named.person_name) == (1, ann, "Ann")
    assert conn.execute("SELECT group_id FROM faces WHERE id = ?", (lone,)).fetchone()[0] == (
        named.group_id)
    assert conn.execute("SELECT group_id FROM faces WHERE id = ?", (other,)).fetchone()[0] is None


def test_create_person_for_face_refuses_a_taken_name_and_writes_nothing(conn):
    add_person(conn, name="Ann")
    photo = add_photo(conn, content_hash="d" * 64)
    group = add_face_group(conn)
    face = add_face(conn, photo_id=photo, group_id=group, vector=VECTOR)

    with pytest.raises(PersonNameTaken):
        create_person_for_face(conn, OWNER, photo, face, "ANN")

    assert _people(conn) == [(OWNER, "Ann")]
    assert conn.execute("SELECT person_id FROM face_groups WHERE id = ?",
                        (group,)).fetchone()[0] is None
