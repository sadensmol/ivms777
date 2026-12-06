"""TECH-76: the person page sets who the person is to the owner — "me" or one relation —
and the page and the People card show it; a bad value, a missing or a foreign person is
refused (design §13, §6)."""

import re

import pytest
from fastapi.testclient import TestClient

from config import Settings
from tests.factories import add_person
from web.app import create_app

OWNER = 1
OTHER_OWNER = 2
MISSING_ID = 999_999
SERGEY = "Sergey"
ANNA = "Anna"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def _relation_in_db(client, person_id: int) -> str | None:
    return _conn(client).execute(
        "SELECT relation FROM people WHERE id = ?", (person_id,)).fetchone()[0]


def _shown_text(html: str) -> str:
    """The text a viewer reads, without the relation select's options, scripts and tags."""
    text = re.sub(r"<select\b.*?</select>", " ", html, flags=re.DOTALL)
    text = re.sub(r"<script\b.*?</script>", " ", text, flags=re.DOTALL)
    return re.sub(r"<[^>]+>", " ", text)


def _shows(html: str, label: str) -> bool:
    return re.search(rf"\b{re.escape(label)}\b", _shown_text(html), re.IGNORECASE) is not None


def _card(client, person_id: int) -> str:
    body = client.get("/people").text
    found = re.search(
        rf'<a\b[^>]*\bperson-card\b[^>]*data-person-id="{person_id}"[^>]*>.*?</a>',
        body, re.DOTALL)
    assert found is not None, f"no card of person {person_id} on /people"
    return found.group(0)


def _relate(client, person_id: int, relation: str):
    return client.post(f"/people/{person_id}/relation", data={"relation": relation})


# --- AC1: mark and clear "me" ------------------------------------------------------------


def test_marking_a_person_as_me_shows_me_on_the_page_and_the_card(client):
    sergey = add_person(_conn(client), name=SERGEY)

    response = _relate(client, sergey, "me")

    assert response.status_code == 200
    assert _shows(response.text, "Me")
    assert _relation_in_db(client, sergey) == "me"
    assert _shows(client.get(f"/people/{sergey}").text, "Me")
    assert _shows(_card(client, sergey), "Me")


def test_clearing_me_removes_the_mark_from_the_page_and_the_card(client):
    sergey = add_person(_conn(client), name=SERGEY)
    _relate(client, sergey, "me")
    assert _relation_in_db(client, sergey) == "me"

    response = _relate(client, sergey, "")

    assert response.status_code == 200
    assert _relation_in_db(client, sergey) is None
    assert not _shows(client.get(f"/people/{sergey}").text, "Me")
    assert not _shows(_card(client, sergey), "Me")


# --- AC3: one relation to me -------------------------------------------------------------


def test_giving_a_person_a_relation_shows_it_on_the_page_and_the_card(client):
    anna = add_person(_conn(client), name=ANNA)

    response = _relate(client, anna, "wife")

    assert response.status_code == 200
    assert _shows(response.text, "wife")
    assert _relation_in_db(client, anna) == "wife"
    assert _shows(client.get(f"/people/{anna}").text, "wife")
    assert _shows(_card(client, anna), "wife")


def test_a_new_relation_replaces_the_old_one(client):
    anna = add_person(_conn(client), name=ANNA)
    _relate(client, anna, "wife")
    assert _relation_in_db(client, anna) == "wife"

    response = _relate(client, anna, "sister")

    assert response.status_code == 200
    assert _relation_in_db(client, anna) == "sister"
    card = _card(client, anna)
    assert _shows(card, "sister") and not _shows(card, "wife")


# --- AC4: refusals -----------------------------------------------------------------------


def test_a_relation_outside_the_list_is_refused_with_its_reason_and_writes_nothing(client):
    anna = add_person(_conn(client), name=ANNA)
    _relate(client, anna, "wife")

    response = _relate(client, anna, "cousin")

    assert response.status_code == 400
    assert response.json()["detail"]
    assert _relation_in_db(client, anna) == "wife"


def test_a_relation_of_a_missing_person_is_a_404(client):
    response = _relate(client, MISSING_ID, "wife")

    assert response.status_code == 404


def test_a_relation_of_another_owners_person_is_a_404_and_changes_nothing(client):
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")

    response = _relate(client, theirs, "me")

    assert response.status_code == 404
    assert _relation_in_db(client, theirs) is None


# --- AC4 with accounts: the signed-in account is the owner (design §3.2) -----------------

PASSWORD = "pass8chr"
FIRST_LOGIN = "relation_first"
SECOND_LOGIN = "relation_second"


@pytest.fixture
def login_app(tmp_path):
    return create_app(Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    ))


def _sign_up(app, login: str) -> tuple[TestClient, int]:
    client = TestClient(app, follow_redirects=False)
    assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
    account_id = app.state.context.conn.execute(
        "SELECT id FROM accounts WHERE login = ?", (login,)).fetchone()["id"]
    return client, int(account_id)


def test_a_signed_in_account_sets_a_relation_of_its_own_person(login_app):
    _sign_up(login_app, FIRST_LOGIN)
    second, second_id = _sign_up(login_app, SECOND_LOGIN)
    anna = add_person(login_app.state.context.conn, owner_id=second_id, name=ANNA)

    response = _relate(second, anna, "wife")

    assert response.status_code == 200
    assert _relation_in_db(second, anna) == "wife"


def test_a_signed_in_account_cannot_set_a_relation_of_another_accounts_person(login_app):
    _, first_id = _sign_up(login_app, FIRST_LOGIN)
    second, _ = _sign_up(login_app, SECOND_LOGIN)
    theirs = add_person(login_app.state.context.conn, owner_id=first_id, name=SERGEY)

    response = _relate(second, theirs, "me")

    assert response.status_code == 404
    assert _relation_in_db(second, theirs) is None
