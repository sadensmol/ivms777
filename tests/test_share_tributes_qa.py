"""TECH-65: a tribute is a memory about one person (design §11), so its share card makes a
memory link, and with names off the person's name never shows (design §3.2)."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.factories import add_face, add_face_group, add_person
from tests.i18n_qa.support import visible_text
from tests.test_share_links_qa import (
    NOW,
    OWNER,
    FixedClock,
    add_film,
    add_photo_with_previews,
    assert_not_found_everywhere,
    link_count,
    share,
)
from web.app import create_app

PERSON = "Anna"
TRIBUTE_TITLE = "Анна и море"
TRIBUTE_DESCRIPTION = "Анна ныряет первой"
TRIBUTE_WORDS = "Анна ныряет первой и смеётся."
NEUTRAL_TITLE = "Shared memory"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        test_client.app.state.clock = FixedClock(NOW)
        yield test_client


def _tribute_of_a_named_person(client) -> int:
    """A tribute to PERSON over photos 1 and 2, with PERSON's named face on both; its group
    id. Stored the way a tribute is: one more `memory` group with kind `tribute`."""
    conn = client.app.state.context.conn
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    person_id = add_person(conn, name=PERSON)
    face_group = add_face_group(conn, person_id=person_id)
    for photo_id in (1, 2):
        add_face(conn, photo_id=photo_id, group_id=face_group, vector=(1.0, 0.0))
    params = {"signature": "", "kind": "tribute", "person_id": person_id, "person_name": PERSON}
    group_id = int(
        conn.execute(
            "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
            " VALUES (?, 'memory', ?, ?, ?, 'accepted', ?)",
            (OWNER, TRIBUTE_TITLE, TRIBUTE_DESCRIPTION, json.dumps(params), NOW.isoformat()),
        ).lastrowid
    )
    conn.executemany(
        "INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
        [(group_id, photo_id, rank) for rank, photo_id in enumerate((1, 2))],
    )
    conn.commit()
    return group_id


def test_with_names_off_a_tribute_shared_from_its_card_hides_the_person(client):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    text = visible_text(response.text)
    assert "Анна" not in text
    assert NEUTRAL_TITLE in text
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404


@pytest.mark.parametrize(
    "unlink",
    [
        pytest.param("DELETE FROM people WHERE name = ?", id="person-deleted"),
        pytest.param(
            "UPDATE face_groups SET person_id = NULL"
            " WHERE person_id = (SELECT id FROM people WHERE name = ?)",
            id="face-detached",
        ),
    ],
)
def test_with_names_off_a_tribute_hides_its_person_after_the_person_is_unlinked(client, unlink):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0")
    conn = client.app.state.context.conn
    conn.execute(unlink, (PERSON,))
    conn.commit()

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    text = visible_text(response.text)
    assert "Анна" not in text
    assert NEUTRAL_TITLE in text
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404


def test_with_names_off_a_film_told_as_a_tribute_is_not_offered(client):
    conn = client.app.state.context.conn
    add_photo_with_previews(client, 1)
    add_person(conn, name=PERSON)
    group_id = int(
        conn.execute(
            "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
            " VALUES (?, 'memory', 'Lake day', 'A calm day', ?, 'accepted', ?)",
            (OWNER, json.dumps({"signature": "", "kind": "event"}), NOW.isoformat()),
        ).lastrowid
    )
    conn.execute("INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, 1, 0)", (group_id,))
    conn.commit()
    add_film(client, group_id, "ru", TRIBUTE_WORDS, decisions={"story": {"tribute": PERSON}})
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Анна" not in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=ru").status_code == 404


def test_with_names_on_a_tribute_shared_from_its_card_shows_its_title_and_film(client):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0", show_names=True)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert TRIBUTE_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 200


def test_deleting_a_tribute_removes_its_links(client):
    group_id = _tribute_of_a_named_person(client)
    token = share(client, "tributes", "memory-0")

    deleted = client.post(f"/organize/memories/{group_id}/delete", follow_redirects=False)

    assert deleted.status_code == 303
    assert link_count(client) == 0
    assert_not_found_everywhere(client, token, 1)
