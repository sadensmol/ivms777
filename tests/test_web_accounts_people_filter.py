"""The person sidebar, filter, chips and name search of the library belong to the
logged-in account (design §3.2, §9): another account never sees or filters by them."""

from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from config import Settings
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.pages import Page, thumb_ids
from web.app import create_app

PASSWORD = "pass8chr"
OWNER_LOGIN = "people_anna"
OTHER_LOGIN = "people_ben"
PERSON_NAME = "Grandmother Olga"
FACE_VECTOR = [1.0] + [0.0] * 511


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert client.post("/signup", data={"login": login, "password": PASSWORD},
                       follow_redirects=False).status_code == 303
    return client


@pytest.fixture
def owner_person(app) -> int:
    """The first account's person, in one photo of the first account (owner 1)."""
    conn = app.state.context.conn
    photo_id = add_photo(conn, owner_id=1, content_hash="pf" * 32, thumb_key="pf.jpg",
                         caption="a woman at the lake")
    person_id = add_person(conn, owner_id=1, name=PERSON_NAME)
    group_id = add_face_group(conn, owner_id=1, person_id=person_id)
    add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)
    return person_id


def test_the_owner_sees_the_person_in_the_library_sidebar(app, owner_person):
    owner = _account(app, OWNER_LOGIN)

    assert PERSON_NAME in owner.get("/library").text


def test_another_account_does_not_see_the_person_in_the_sidebar(app, owner_person):
    _account(app, OWNER_LOGIN)
    other = _account(app, OTHER_LOGIN)

    assert PERSON_NAME not in other.get("/library").text


def test_another_account_cannot_filter_by_the_person(app, owner_person):
    _account(app, OWNER_LOGIN)
    other = _account(app, OTHER_LOGIN)

    page = other.get(f"/library?person={owner_person}").text

    assert PERSON_NAME not in page
    assert thumb_ids(page) == []


def test_another_account_cannot_find_the_person_by_name(app, owner_person):
    _account(app, OWNER_LOGIN)
    other = _account(app, OTHER_LOGIN)

    html = other.get(f"/library?q={quote(PERSON_NAME)}").text
    page = Page(html)

    assert PERSON_NAME not in page.text
    echoes = [e for e in page.elements
              if any(PERSON_NAME in value for value in e.attrs.values())]
    assert [(e.tag, e.attrs.get("name")) for e in echoes] == [("input", "q")]
    assert thumb_ids(html) == []
