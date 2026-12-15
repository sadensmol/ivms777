"""TECH-75 regressions: a delete never touches what is not one of the owner's memories (AC8),
and a memory id is never given out again, so a stale page cannot delete a new memory
(AC5, D10) — design §6, §11."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import (
    Memory,
    add_tribute,
    delete_memory,
    read_memories,
    replace_memories,
)
from tests.factories import NOW, add_photo
from tests.test_tribute_qa import CAKE_TEXT, CAKE_TITLE, LEGEND_TEXT, LEGEND_TITLE, OWNER, SIGNATURE
from web.app import create_app

STRANGER = 2
BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
THEIRS = "Their trip"
THEIRS_TEXT = "Snow on the pass."
ALBUM = "A saved album"
UNKNOWN_ID = 9_999


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _seed(conn) -> dict[str, int]:
    """The owner's memory, a stranger's memory and the owner's non-memory group;
    name -> group id."""
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg", caption="the sea")
    add_photo(conn, photo_id=2, owner_id=STRANGER, content_hash="h2", thumb_key="2.jpg",
              caption="the snow")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [1], SIGNATURE)])
    replace_memories(conn, STRANGER, [Memory(THEIRS, THEIRS_TEXT, [2], SIGNATURE)])
    conn.execute("INSERT INTO groups(owner_id, kind, name, status, created_at)"
                 " VALUES (?, 'album', ?, 'accepted', ?)", (OWNER, ALBUM, NOW))
    return {row["name"]: int(row["id"]) for row in conn.execute("SELECT id, name FROM groups")}


def _names(conn) -> set[str]:
    return {row["name"] for row in conn.execute("SELECT name FROM groups")}


def _fts_ids(conn, term: str) -> set[int]:
    return {int(row[0]) for row in conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (term,))}


# --- AC8: the store refuses what is not the owner's memory ------------------------------


@pytest.mark.parametrize("target", [
    pytest.param(THEIRS, id="another-owners-memory"),
    pytest.param(ALBUM, id="not-a-memory"),
])
def test_the_store_does_not_delete_what_is_not_the_owners_memory(conn, target):
    ids = _seed(conn)

    deleted = delete_memory(conn, OWNER, ids[target])

    assert deleted is False
    assert _names(conn) == {BEACH, THEIRS, ALBUM}
    assert _fts_ids(conn, "snow") == {ids[THEIRS]}


def test_the_store_does_not_delete_an_unknown_id(conn):
    _seed(conn)

    assert delete_memory(conn, OWNER, UNKNOWN_ID) is False
    assert _names(conn) == {BEACH, THEIRS, ALBUM}


# --- AC8: the route answers 404 and deletes nothing -------------------------------------


@pytest.mark.parametrize("target", [
    pytest.param(THEIRS, id="another-owners-memory"),
    pytest.param(ALBUM, id="not-a-memory"),
    pytest.param(None, id="unknown-id"),
])
def test_the_route_refuses_what_is_not_the_owners_memory_with_404(client, target):
    conn = client.app.state.context.conn
    ids = _seed(conn)
    group_id = UNKNOWN_ID if target is None else ids[target]

    response = client.post(f"/organize/memories/{group_id}/delete", follow_redirects=False)

    assert response.status_code == 404
    assert _names(conn) == {BEACH, THEIRS, ALBUM}


# --- D10: a deleted id is never given to a new memory -----------------------------------


def test_a_new_tribute_never_takes_the_id_of_a_deleted_one(conn):
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg", caption="the cake")
    first = add_tribute(conn, OWNER, Memory(CAKE_TITLE, CAKE_TEXT, [1], SIGNATURE,
                                            kind="tribute", person_id=7, person_name="Anna"))
    assert delete_memory(conn, OWNER, first) is True

    second = add_tribute(conn, OWNER, Memory(LEGEND_TITLE, LEGEND_TEXT, [1], SIGNATURE,
                                             kind="tribute", person_id=7, person_name="Anna"))

    assert second > first


def test_rebuilt_memories_never_take_the_id_of_a_deleted_one(conn):
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg", caption="the sea")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [1], SIGNATURE)])
    deleted = int(conn.execute("SELECT id FROM groups WHERE name = ?", (BEACH,)).fetchone()["id"])
    assert delete_memory(conn, OWNER, deleted) is True

    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [1], SIGNATURE)])

    assert int(conn.execute("SELECT id FROM groups WHERE name = ?",
                            (BEACH,)).fetchone()["id"]) > deleted


def test_a_stale_delete_of_a_deleted_tribute_leaves_the_new_tribute(client):
    conn = client.app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg", caption="the cake")
    first = add_tribute(conn, OWNER, Memory(CAKE_TITLE, CAKE_TEXT, [1], SIGNATURE,
                                            kind="tribute", person_id=7, person_name="Anna"))
    stale_url = f"/organize/memories/{first}/delete"
    assert client.post(stale_url, follow_redirects=False).status_code == 303
    add_tribute(conn, OWNER, Memory(LEGEND_TITLE, LEGEND_TEXT, [1], SIGNATURE,
                                    kind="tribute", person_id=7, person_name="Anna"))

    response = client.post(stale_url, follow_redirects=False)

    assert response.status_code == 404
    assert [memory.title for memory in read_memories(conn, OWNER)] == [LEGEND_TITLE]
