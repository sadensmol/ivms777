"""A tribute job belongs to the account that asked for it (design §3.2, §11): another
account never sees it, cancels it or replaces it, and its own Create waits in line."""

import time

import pytest
from fastapi.testclient import TestClient

from albums.tribute import tribute_people
from config import Settings
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.pages import Page
from tests.test_tribute import (
    ANNA,
    BEN,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    TributeModel,
    answer,
    shot,
)
from web.app import create_app
from web.tributes_api import CANCEL_URL, CREATE_URL, PROGRESS_URL, WAITING

PASSWORD = "pass8chr"
OWNER = 1
OTHER = 2
WAIT_S = 10.0


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


@pytest.fixture
def accounts(app) -> tuple[TestClient, TestClient]:
    clients = []
    for login in ("trib_anna", "trib_ben"):
        client = TestClient(app, follow_redirects=False)
        assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
        clients.append(client)
    return clients[0], clients[1]


def _person_with_photos(app, owner_id: int, name: str, first_photo: int) -> int:
    conn = app.state.context.conn
    person = add_person(conn, owner_id=owner_id, name=name)
    group = add_face_group(conn, owner_id=owner_id, person_id=person)
    for offset in range(3):
        photo_id = first_photo + offset
        add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"t{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption=f"a garden party, picture {photo_id}",
                  shot_at=shot(offset), width=4000, height=3000, ai_title=f"caption {photo_id}")
        add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))
    return person


def _names(body: str, name: str) -> bool:
    page = Page(body)
    return name in page.text or any(name in v for e in page.elements for v in e.attrs.values())


def _wait_for(condition) -> bool:
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


@pytest.fixture
def owners_running_job(app, accounts) -> TributeModel:
    """The first account's tribute job, held in its writing call."""
    owner, _ = accounts
    anna = _person_with_photos(app, OWNER, ANNA, 1)
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3]),
                          BEN: answer(LEGEND_TITLE, LEGEND_TEXT, [11, 12, 13])},
                         hold_for=ANNA)
    app.state.inference_override = model
    assert owner.post(CREATE_URL, data={"person_id": anna}).status_code == 303
    assert model.entered.wait(WAIT_S), "the writing call never started"
    yield model
    model.release.set()
    app.state.await_tribute()


def test_another_account_sees_nothing_of_a_running_tribute(app, accounts, owners_running_job):
    owner, other = accounts

    progress = other.get(PROGRESS_URL)
    page = other.get("/organize?by=tributes").text

    assert progress.headers.get("HX-Refresh") == "true" and not _names(progress.text, ANNA)
    assert not _names(page, ANNA)
    assert ANNA in Page(owner.get(PROGRESS_URL).text).text


def test_another_accounts_cancel_leaves_the_tribute_running(app, accounts, owners_running_job):
    _, other = accounts

    other.post(CANCEL_URL)

    assert not app.state.tribute_job.cancel.is_set()
    assert app.state.tribute_job.owner_id == OWNER


def test_another_account_cannot_make_a_tribute_of_the_first_accounts_person(
        app, accounts, owners_running_job):
    _, other = accounts
    anna = next(iter(app.state.context.conn.execute(
        "SELECT id FROM people WHERE owner_id = ?", (OWNER,))))["id"]

    assert other.post(CREATE_URL, data={"person_id": anna}).status_code == 404


def test_another_accounts_create_waits_and_both_tributes_are_made(app, accounts, owners_running_job):
    _, other = accounts
    ben = _person_with_photos(app, OTHER, BEN, 11)

    other.post(CREATE_URL, data={"person_id": ben})

    assert not app.state.tribute_job.cancel.is_set()
    assert WAITING in Page(other.get(PROGRESS_URL).text).text
    owners_running_job.release.set()
    conn = app.state.context.conn
    assert _wait_for(lambda: app.state.tribute_job is None)
    app.state.await_tribute()
    assert tribute_people(conn, OWNER) == {1}
    assert tribute_people(conn, OTHER) == {ben}
