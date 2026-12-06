"""Deleting a memory acts for the signed-in account (design §3.2, §11): an account deletes
its own memory, and another account's memory answers 404 and stays."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from tests.factories import add_photo
from web.app import create_app

PASSWORD = "pass8chr"
FIRST_LOGIN = "memdel_first"
SECOND_LOGIN = "memdel_second"
FIRST_TITLE = "First account's beach"
SECOND_TITLE = "Second account's woods"
SIGNATURE = "sig"


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


def _sign_up(app, login: str) -> TestClient:
    client = TestClient(app, follow_redirects=False)
    assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
    return client


def _account_id(app, login: str) -> int:
    return int(app.state.context.conn.execute(
        "SELECT id FROM accounts WHERE login = ?", (login,)).fetchone()["id"])


def _memory_of(app, owner_id: int, title: str, first_photo: int) -> int:
    conn = app.state.context.conn
    photo_ids = [first_photo, first_photo + 1]
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"md{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="a day out",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")
    replace_memories(conn, owner_id, [Memory(title, "A day out.", photo_ids, SIGNATURE)])
    return int(conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory' AND name = ?",
        (owner_id, title)).fetchone()["id"])


def _memory_exists(app, group_id: int) -> bool:
    return app.state.context.conn.execute(
        "SELECT 1 FROM groups WHERE id = ? AND kind = 'memory'", (group_id,)).fetchone() is not None


@pytest.fixture
def two_accounts(app) -> tuple[int, int, TestClient]:
    """Each account's memory id, and a client signed in as the second account."""
    _sign_up(app, FIRST_LOGIN)
    second = _sign_up(app, SECOND_LOGIN)
    first_memory = _memory_of(app, _account_id(app, FIRST_LOGIN), FIRST_TITLE, 1)
    second_memory = _memory_of(app, _account_id(app, SECOND_LOGIN), SECOND_TITLE, 11)
    return first_memory, second_memory, second


def test_an_account_cannot_delete_another_accounts_memory(app, two_accounts):
    first_memory, _, second = two_accounts

    response = second.post(f"/organize/memories/{first_memory}/delete")

    assert response.status_code == 404
    assert _memory_exists(app, first_memory)


def test_an_account_deletes_its_own_memory(app, two_accounts):
    first_memory, second_memory, second = two_accounts

    response = second.post(f"/organize/memories/{second_memory}/delete")

    assert response.status_code == 303
    assert not _memory_exists(app, second_memory)
    assert _memory_exists(app, first_memory)
