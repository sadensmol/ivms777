"""Regression test (TECH-64 PR round 2, item pr2-memory-delete): a logged-in account
deletes its own memory by its stored id (design §3.2, §11, §13), whatever its account id."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from tests.factories import add_photo
from web.app import create_app

PASSWORD = "pass8chr"
FIRST_LOGIN = "memories_first"
SECOND_LOGIN = "memories_second"
SECOND_ACCOUNT = 2
MEMORY_TITLE = "Beach day"
MEMORY_TEXT = "A warm afternoon by the water."
SIGNATURE = "qa-signature"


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


def test_a_second_account_deletes_its_own_memory(app):
    _account(app, FIRST_LOGIN)
    second = _account(app, SECOND_LOGIN)
    conn = app.state.context.conn
    for photo_id in (21, 22):
        add_photo(conn, photo_id=photo_id, owner_id=SECOND_ACCOUNT, content_hash=f"m{photo_id}",
                  thumb_key=f"{photo_id}.jpg", shot_at=f"2025-07-12T1{photo_id % 10}:00:00")
    replace_memories(conn, SECOND_ACCOUNT,
                     [Memory(MEMORY_TITLE, MEMORY_TEXT, [21, 22], SIGNATURE)])
    group_id = conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'", (SECOND_ACCOUNT,)
    ).fetchone()["id"]

    response = second.post(f"/organize/memories/{group_id}/delete", follow_redirects=False)

    assert response.status_code == 303
    assert conn.execute("SELECT 1 FROM groups WHERE id = ?", (group_id,)).fetchone() is None
