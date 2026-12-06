"""TECH-86 regressions: the nickname column self-heals on an existing library and keeps its
people; a nickname is the owner's own text, escaped on the page and scoped to the owner
(design §6, §13)."""

import pytest
from fastapi.testclient import TestClient

from db.connection import connect, migrate
from ingest.people import get_person, set_nickname
from tests.factories import add_person
from tests.tech86_qa.support import FULL_NAME, NICKNAME, OWNER
from web.app import create_app

OTHER_OWNER = 2
MARKUP = '"><script>alert(1)</script>'


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def test_a_library_without_the_nickname_column_gets_it_and_keeps_its_people(tmp_path):
    conn = connect(tmp_path / "old.db")
    migrate(conn)
    person = add_person(conn, name=FULL_NAME)
    conn.execute("ALTER TABLE people DROP COLUMN nickname")

    migrate(conn)

    stored = get_person(conn, OWNER, person)
    assert stored is not None
    assert (stored.name, stored.nickname) == (FULL_NAME, None)
    assert set_nickname(conn, OWNER, person, NICKNAME).nickname == NICKNAME


def test_a_nickname_with_markup_is_shown_as_text(client):
    person = add_person(_conn(client), name=FULL_NAME)

    response = client.post(f"/people/{person}/nickname", data={"nickname": MARKUP})

    assert response.status_code == 200
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text
    assert "<script>alert(1)</script>" not in response.text
    assert "<script>alert(1)</script>" not in client.get(f"/people/{person}").text
    assert get_person(_conn(client), OWNER, person).nickname == MARKUP


def test_another_owners_person_cannot_be_given_a_nickname(client):
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name=FULL_NAME)

    response = client.post(f"/people/{theirs}/nickname", data={"nickname": NICKNAME})

    assert response.status_code == 404
    assert get_person(_conn(client), OTHER_OWNER, theirs).nickname is None
