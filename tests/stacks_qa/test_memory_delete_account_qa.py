"""Regression tests (TECH-64 PR round 2, item pr2-memory-delete): a logged-in account
deletes its own memory by its stored id (design §3.2, §11, §13), whatever its account id,
and its delete never moves or stops another account's film."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from tests.factories import add_photo
from web.app import create_app

PASSWORD = "pass8chr"
FIRST_LOGIN = "memories_first"
SECOND_LOGIN = "memories_second"
FIRST_ACCOUNT, SECOND_ACCOUNT = 1, 2
SIGNATURE = "qa-signature"
FEED_RUN = 5
# The first account's memories, keyed by size: the woods walk (3 photos) is memory-0 and
# the beach day (2) memory-1. The second account's one memory is its own memory-0.
FIRST_BUILDING = ("memory-0", "en")
FIRST_QUEUED = ("memory-1", "ru")
SECOND_BUILDING = ("memory-0", "en")


@pytest.fixture
def app(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.require_login = True
    return create_app(settings)


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert client.post("/signup", data={"login": login, "password": PASSWORD},
                       follow_redirects=False).status_code == 303
    return client


def _photos(conn, owner_id: int, photo_ids: list[int]) -> None:
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"m{photo_id}",
                  thumb_key=f"{photo_id}.jpg", shot_at=f"2025-07-12T1{photo_id % 10}:00:00")


@pytest.fixture
def accounts(app) -> dict:
    """Both accounts logged in; the first has two memories, the second has one."""
    _account(app, FIRST_LOGIN)
    second = _account(app, SECOND_LOGIN)
    conn = app.state.context.conn
    _photos(conn, FIRST_ACCOUNT, [1, 2])
    _photos(conn, FIRST_ACCOUNT, [3, 4, 5])
    replace_memories(conn, FIRST_ACCOUNT, [
        Memory("Beach day", "A warm afternoon by the water.", [1, 2], SIGNATURE),
        Memory("Woods walk", "Rain all day in the woods.", [3, 4, 5], SIGNATURE),
    ])
    _photos(conn, SECOND_ACCOUNT, [21, 22])
    replace_memories(conn, SECOND_ACCOUNT, [
        Memory("Lake trip", "A cold swim at dawn.", [21, 22], SIGNATURE),
    ])
    second_memory = conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'", (SECOND_ACCOUNT,)
    ).fetchone()["id"]
    return {"second": second, "conn": conn, "second_memory": second_memory}


def test_a_second_account_deletes_its_own_memory(accounts):
    response = accounts["second"].post(
        f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

    assert response.status_code == 303
    assert accounts["conn"].execute(
        "SELECT 1 FROM groups WHERE id = ?", (accounts["second_memory"],)).fetchone() is None


def test_a_memory_delete_leaves_another_accounts_running_and_queued_films_alone(app, accounts):
    state = app.state
    state.feed_run = FEED_RUN
    state.feed_building, state.feed_owner = FIRST_BUILDING, FIRST_ACCOUNT
    state.feed_queued, state.feed_queued_owner = FIRST_QUEUED, FIRST_ACCOUNT

    response = accounts["second"].post(
        f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

    assert response.status_code == 303
    assert state.feed_run == FEED_RUN
    assert (state.feed_building, state.feed_owner) == (FIRST_BUILDING, FIRST_ACCOUNT)
    assert (state.feed_queued, state.feed_queued_owner) == (FIRST_QUEUED, FIRST_ACCOUNT)


def test_a_memory_delete_stops_the_accounts_own_film_of_that_memory(app, accounts):
    state = app.state
    state.feed_run = FEED_RUN
    state.feed_building, state.feed_owner = SECOND_BUILDING, SECOND_ACCOUNT

    response = accounts["second"].post(
        f"/organize/memories/{accounts['second_memory']}/delete", follow_redirects=False)

    assert response.status_code == 303
    assert state.feed_run > FEED_RUN
    assert state.feed_building is None
