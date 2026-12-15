"""TECH-86 AC2: the person page sets, clears and refuses a nickname, "Name in films"
(design §13, docs/ui.md)."""

import pytest
from fastapi.testclient import TestClient

from ingest.people import get_person
from tests.factories import add_person
from tests.tech86_qa.support import FULL_NAME, NICKNAME, OWNER
from web.app import create_app

NICKNAME_MAX = 80


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def _nickname(client, person_id: int) -> str | None:
    person = get_person(_conn(client), OWNER, person_id)
    assert person is not None
    return person.nickname


def test_a_posted_nickname_is_stored_and_shown_on_the_person_page(client):
    person = add_person(_conn(client), name=FULL_NAME)

    response = client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})

    assert response.status_code == 200
    assert NICKNAME in response.text
    assert _nickname(client, person) == NICKNAME
    assert NICKNAME in client.get(f"/people/{person}").text


def test_an_empty_nickname_clears_it(client):
    person = add_person(_conn(client), name=FULL_NAME)
    client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})
    assert _nickname(client, person) == NICKNAME

    response = client.post(f"/people/{person}/nickname", data={"nickname": "   "})

    assert response.status_code == 200
    assert _nickname(client, person) is None
    assert NICKNAME not in client.get(f"/people/{person}").text


def test_a_nickname_of_the_longest_length_is_stored(client):
    person = add_person(_conn(client), name=FULL_NAME)
    longest = "д" * NICKNAME_MAX

    response = client.post(f"/people/{person}/nickname", data={"nickname": longest})

    assert response.status_code == 200
    assert _nickname(client, person) == longest


def test_a_too_long_nickname_is_refused_and_nothing_changes(client):
    person = add_person(_conn(client), name=FULL_NAME)
    client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})
    assert _nickname(client, person) == NICKNAME

    response = client.post(
        f"/people/{person}/nickname", data={"nickname": "д" * (NICKNAME_MAX + 1)}
    )

    assert response.status_code == 400
    assert response.json()["detail"]
    assert _nickname(client, person) == NICKNAME
