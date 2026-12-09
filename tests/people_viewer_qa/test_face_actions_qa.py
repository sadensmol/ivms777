"""TECH-90 AC9-AC11, AC13: the face viewer's per-face actions. Link moves only the face shown
to another person, Not this person on a deleted face is refused, and Delete face hides the
face for good, everywhere, while the photo stays. Every action is scoped to the owner
(design §6, §13)."""

import io
import re

import pytest
from PIL import Image

from inference.models_client import DetectedFace
from ingest.faces import FaceStageParams, faces_handler
from ingest.jobs import reprocess_one
from ingest.people import dismiss_face, people_in_photos
from ingest.worker import drain
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.people_viewer_qa.support import (
    MISSING_ID,
    OTHER_OWNER,
    OWNER,
    conn_of,
    face_row,
    group_exists,
    group_person,
    group_with_faces,
    photo,
)

SCAN_PARAMS = FaceStageParams(match_threshold=0.5, input_edge=1280)
SCAN_MODEL = "buffalo-l@test"
SCAN_SCORE = 0.8
FACE_BOX = (0.2, 0.2, 0.3, 0.3)
FACE_DIMENSIONS = 512


def _link(client, face_id: int, person_id: int):
    return client.post(f"/faces/face/{face_id}/link", data={"person_id": str(person_id)})


def _delete(client, face_id: int):
    return client.post(f"/faces/face/{face_id}/delete")


def _person(client, name: str, owner_id: int = OWNER) -> int:
    return add_person(conn_of(client), owner_id=owner_id, name=name)


def _photos(client, count: int, owner_id: int = OWNER) -> list[int]:
    return [photo(client, owner_id=owner_id) for _ in range(count)]


def _refused(response) -> bool:
    return response.status_code == 404 and bool(response.json().get("detail"))


def _tiles(body: str) -> list[int]:
    return [int(found) for found in re.findall(r'class="tile" href="/photo/(\d+)\?', body)]


# AC9 — Link moves only the face shown to the chosen person.


def test_link_moves_only_the_face_shown_into_the_targets_largest_group_pinned(client):
    ann, bob = _person(client, "Ann"), _person(client, "Bob")
    ann_group, (shown, stays) = group_with_faces(client, _photos(client, 2), person_id=ann)
    group_with_faces(client, _photos(client, 1), person_id=bob)
    bob_largest, _ = group_with_faces(client, _photos(client, 3), person_id=bob)

    response = _link(client, shown, bob)

    assert response.is_success
    assert (face_row(client, shown)["group_id"], face_row(client, shown)["pinned"]) == (
        bob_largest,
        1,
    )
    assert face_row(client, stays)["group_id"] == ann_group
    assert group_person(client, ann_group) == ann


def test_link_to_a_person_with_no_group_moves_the_face_into_a_new_pinned_group_of_theirs(
    client,
):
    ann, bob = _person(client, "Ann"), _person(client, "Bob")
    ann_group, (shown, stays) = group_with_faces(client, _photos(client, 2), person_id=ann)

    response = _link(client, shown, bob)

    moved = face_row(client, shown)
    assert response.is_success
    assert moved["group_id"] not in (None, ann_group)
    assert group_person(client, moved["group_id"]) == bob
    assert moved["pinned"] == 1
    assert face_row(client, stays)["group_id"] == ann_group


def test_link_of_a_face_alone_in_its_group_attaches_its_group(client):
    bob = _person(client, "Bob")
    group_with_faces(client, _photos(client, 2), person_id=bob)
    lone_group, (lone,) = group_with_faces(client, _photos(client, 1), pinned=True)

    response = _link(client, lone, bob)

    assert response.is_success
    assert face_row(client, lone)["group_id"] == lone_group
    assert group_person(client, lone_group) == bob


def test_link_to_a_missing_person_is_refused_and_writes_nothing(client):
    ann = _person(client, "Ann")
    ann_group, (shown, _) = group_with_faces(client, _photos(client, 2), person_id=ann)

    response = _link(client, shown, MISSING_ID)

    assert _refused(response)
    assert (face_row(client, shown)["group_id"], face_row(client, shown)["pinned"]) == (
        ann_group,
        0,
    )


# AC10 — Not this person on a deleted face is refused: the face stays hidden.


def test_not_this_person_on_a_deleted_face_is_refused_and_keeps_it_hidden(client):
    ann = _person(client, "Ann")
    _, (deleted, _) = group_with_faces(client, _photos(client, 2), person_id=ann)
    assert _delete(client, deleted).is_success

    response = client.post(f"/faces/face/{deleted}/release")

    assert _refused(response)
    assert (face_row(client, deleted)["group_id"], face_row(client, deleted)["dismissed"]) == (
        None,
        1,
    )


# AC11 — Delete face hides the face for good; the photo stays.


def test_delete_face_hides_the_face_out_of_its_group_and_keeps_the_photo(client):
    ann = _person(client, "Ann")
    photos = _photos(client, 2)
    group, (deleted, stays) = group_with_faces(client, photos, person_id=ann)

    response = _delete(client, deleted)

    assert response.is_success
    assert (face_row(client, deleted)["group_id"], face_row(client, deleted)["dismissed"]) == (
        None,
        1,
    )
    assert face_row(client, stays)["group_id"] == group
    assert client.get(f"/photo/{photos[0]}").status_code == 200


def test_delete_of_the_last_face_of_a_group_deletes_the_group(client):
    group, (only,) = group_with_faces(client, _photos(client, 1), pinned=True)

    response = _delete(client, only)

    assert response.is_success
    assert not group_exists(client, group)


def test_a_deleted_face_leaves_the_person_page_the_card_and_the_group_page(client):
    ann = _person(client, "Ann")
    deleted_photo, kept_photo = _photos(client, 2)
    group, (deleted, kept) = group_with_faces(client, [deleted_photo, kept_photo], person_id=ann)

    assert _delete(client, deleted).is_success

    person_page = client.get(f"/people/{ann}").text
    card = re.search(rf'data-person-id="{ann}">(.*?)</a>', client.get("/people").text, re.DOTALL)
    group_page = client.get(f"/faces/{group}").text
    assert f"/faces/crop/{deleted}" not in person_page
    assert f"/faces/crop/{kept}" in person_page
    assert f'src="/thumb/{deleted_photo}"' not in person_page
    assert f'src="/thumb/{kept_photo}"' in person_page
    assert card is not None and "1 face" in card[1] and "2 faces" not in card[1]
    assert f"/faces/crop/{deleted}" not in group_page
    assert "1 face" in group_page


def test_a_deleted_face_leaves_faces_to_name(client):
    group, (only,) = group_with_faces(client, _photos(client, 1), pinned=True)
    assert f'href="/faces/{group}"' in client.get("/people").text

    assert _delete(client, only).is_success

    assert f'href="/faces/{group}"' not in client.get("/people").text


def test_a_deleted_face_leaves_the_photo_faces_layer_and_the_people_filter(client):
    ann = _person(client, "Ann")
    deleted_photo, kept_photo = _photos(client, 2)
    _, (deleted, _) = group_with_faces(client, [deleted_photo, kept_photo], person_id=ann)

    assert _delete(client, deleted).is_success

    layer = client.get(f"/photo/{deleted_photo}/faces").text
    assert f'data-face-id="{deleted}"' not in layer
    assert _tiles(client.get(f"/library?person={ann}").text) == [kept_photo]


def _basis(index: int) -> tuple[float, ...]:
    return tuple(1.0 if i == index else 0.0 for i in range(FACE_DIMENSIONS))


class _FaceClient:
    """`ModelsClient.detect_faces` alone: finds the same face again."""

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        return [DetectedFace(box=FACE_BOX, score=SCAN_SCORE, vector=_basis(0), model=SCAN_MODEL)]


def test_a_new_scan_that_finds_a_deleted_face_again_keeps_it_hidden(conn, tmp_path):
    originals = LocalStorage(tmp_path / "orig")
    photo_id = add_photo(conn, content_hash="9a" * 32)
    key = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), "gray").save(buffer, format="JPEG")
    originals.write(key, buffer.getvalue())
    ann = add_person(conn, name="Ann")
    group = add_face_group(conn, person_id=ann)
    deleted = add_face(conn, photo_id=photo_id, group_id=group, vector=_basis(0), box=FACE_BOX)
    dismiss_face(conn, OWNER, deleted)

    reprocess_one(conn, photo_id, "faces")
    drain(conn, {"faces": faces_handler(originals, _FaceClient(), SCAN_PARAMS)}, ("faces",))

    rows = conn.execute(
        "SELECT id, group_id, dismissed FROM faces WHERE photo_id = ?", (photo_id,)
    ).fetchall()
    assert [tuple(row) for row in rows] == [(deleted, None, 1)]
    assert people_in_photos(conn, OWNER, [photo_id]) == {}


# AC13 — an action on another owner's face or person, or a missing one, is 404 and writes
# nothing.


def test_an_action_on_the_owners_face_leaves_another_owners_face_alone(client):
    _, (own,) = group_with_faces(client, _photos(client, 1), pinned=True)
    theirs_group, (theirs,) = group_with_faces(
        client, _photos(client, 1, owner_id=OTHER_OWNER), owner_id=OTHER_OWNER, pinned=True
    )

    response = _delete(client, own)

    assert response.is_success
    assert face_row(client, own)["dismissed"] == 1
    assert (face_row(client, theirs)["group_id"], face_row(client, theirs)["dismissed"]) == (
        theirs_group,
        0,
    )


def test_link_of_another_owners_face_is_refused_and_writes_nothing(client):
    bob = _person(client, "Bob")
    theirs_group, (theirs,) = group_with_faces(
        client, _photos(client, 1, owner_id=OTHER_OWNER), owner_id=OTHER_OWNER
    )

    response = _link(client, theirs, bob)

    assert _refused(response)
    assert face_row(client, theirs)["group_id"] == theirs_group
    assert group_person(client, theirs_group) is None


def test_link_to_another_owners_person_is_refused_and_writes_nothing(client):
    ann = _person(client, "Ann")
    zed = _person(client, "Zed", owner_id=OTHER_OWNER)
    ann_group, (shown, _) = group_with_faces(client, _photos(client, 2), person_id=ann)

    response = _link(client, shown, zed)

    assert _refused(response)
    assert face_row(client, shown)["group_id"] == ann_group
    assert group_person(client, ann_group) == ann


def test_delete_of_another_owners_face_is_refused_and_writes_nothing(client):
    zed = _person(client, "Zed", owner_id=OTHER_OWNER)
    theirs_group, (theirs, _) = group_with_faces(
        client, _photos(client, 2, owner_id=OTHER_OWNER), owner_id=OTHER_OWNER, person_id=zed
    )

    response = _delete(client, theirs)

    assert _refused(response)
    assert (face_row(client, theirs)["group_id"], face_row(client, theirs)["dismissed"]) == (
        theirs_group,
        0,
    )


@pytest.mark.parametrize("action", ["link", "delete"])
def test_an_action_on_a_missing_face_is_refused(client, action):
    bob = _person(client, "Bob")

    response = client.post(f"/faces/face/{MISSING_ID}/{action}", data={"person_id": str(bob)})

    assert _refused(response)
