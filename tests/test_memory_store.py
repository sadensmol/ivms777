import pytest
from fastapi.testclient import TestClient

from albums.memory_store import (
    Memory,
    add_tribute,
    album_key_for_group,
    current_signature,
    delete_memory,
    photo_ids_for_group,
    read_memories,
    replace_memories,
    stored_signature,
)
from chat.agent import find_memories
from feed.ideas import read_idea, set_idea
from feed.notes import add_note, read_notes
from feed.store import Presentation, read_presentation, save_presentation
from tests.factories import NOW, add_photo
from tests.test_tribute import (
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    OWNER,
    SIGNATURE,
    store_tribute,
)
from web.app import create_app


def _photo(conn, pid, **cols):
    return add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg", **cols)


def test_replace_then_read_round_trips_in_rank_order(conn):
    _photo(conn, 1); _photo(conn, 2); _photo(conn, 3)
    replace_memories(conn, owner_id=1, memories=[
        Memory(title="Family night in Ontario",
               description="A family having fun, 22 Nov 1999.",
               photo_ids=[2, 3, 1], signature="3:2026-01-01T00:00:00"),
    ])
    stored = read_memories(conn, owner_id=1)
    assert len(stored) == 1
    assert stored[0].title == "Family night in Ontario"
    assert stored[0].photo_ids == [2, 3, 1]  # cover (rank 0) first


def test_replace_clears_the_previous_memories(conn):
    _photo(conn, 1)
    sig = "1:2026-01-01T00:00:00"
    replace_memories(conn, 1, [Memory("Old", "old.", [1], sig)])
    replace_memories(conn, 1, [Memory("New", "new.", [1], sig)])
    titles = [m.title for m in read_memories(conn, 1)]
    assert titles == ["New"]


def _fts_hits(conn, term):
    return conn.execute(
        "SELECT count(*) FROM memory_fts WHERE memory_fts MATCH ?", (term,)
    ).fetchone()[0]


def test_replace_memories_indexes_and_reindexes_the_fts(conn):
    _photo(conn, 1); _photo(conn, 2)
    replace_memories(conn, 1, [Memory("Trip to Borjomi", "Hiking in Borjomi.", [1], "s")])
    assert _fts_hits(conn, "borjomi") == 1
    # A rebuild swaps the index in lockstep: the old term is gone, the new one indexed.
    replace_memories(conn, 1, [Memory("Ontario night", "Cozy at home.", [2], "s")])
    assert _fts_hits(conn, "borjomi") == 0
    assert _fts_hits(conn, "ontario") == 1


def test_backfill_indexes_memories_that_predate_the_fts(conn):
    from db.connection import _backfill_memory_fts
    _photo(conn, 1)
    conn.execute(
        "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
        " VALUES (1, 'memory', 'Trip to Borjomi', 'Hiking in Borjomi.', '{}', 'accepted', '2024-01-01T00:00:00')"
    )
    assert _fts_hits(conn, "borjomi") == 0  # built before memory_fts existed
    _backfill_memory_fts(conn)
    assert _fts_hits(conn, "borjomi") == 1
    _backfill_memory_fts(conn)  # idempotent — no duplicate rows
    assert _fts_hits(conn, "borjomi") == 1


def test_memories_are_owner_scoped(conn):
    add_photo(conn, photo_id=1, owner_id=1, content_hash="a", thumb_key="a.jpg")
    add_photo(conn, photo_id=2, owner_id=2, content_hash="b", thumb_key="b.jpg")
    replace_memories(conn, 1, [Memory("Mine", "d.", [1], "s")])
    replace_memories(conn, 2, [Memory("Theirs", "d.", [2], "s")])
    assert [m.title for m in read_memories(conn, 1)] == ["Mine"]


def test_signature_changes_when_a_photo_is_added(conn):
    _photo(conn, 1, caption="a", updated_at="2026-01-01T00:00:00")
    before = current_signature(conn, 1)
    _photo(conn, 2, caption="b", updated_at="2026-02-02T00:00:00")
    assert current_signature(conn, 1) != before


def test_album_key_for_group_matches_organize_position(conn):
    # The album key is the memory's position in read_memories order (size desc,
    # then id) — the same order MemoriesOrganizer numbers albums, so chat links
    # into the exact grid Organize shows.
    for pid in (1, 2, 3, 4, 5):
        _photo(conn, pid)
    replace_memories(conn, 1, [
        Memory("Small", "two.", [1, 2], "s"),          # inserted first → id smaller
        Memory("Big", "three.", [3, 4, 5], "s"),       # more photos → sorts first
    ])
    ids = {row["name"]: row["id"] for row in conn.execute(
        "SELECT id, name FROM groups WHERE owner_id = 1 AND kind = 'memory'")}
    assert album_key_for_group(conn, 1, ids["Big"]) == "memory-0"    # 3 photos, first
    assert album_key_for_group(conn, 1, ids["Small"]) == "memory-1"  # 2 photos, second
    assert album_key_for_group(conn, 1, 9999) is None                # unknown group


def test_album_key_for_group_is_owner_scoped(conn):
    add_photo(conn, photo_id=1, owner_id=1, content_hash="a", thumb_key="a.jpg")
    add_photo(conn, photo_id=2, owner_id=2, content_hash="b", thumb_key="b.jpg")
    replace_memories(conn, 2, [Memory("Theirs", "d.", [2], "s")])
    theirs = conn.execute(
        "SELECT id FROM groups WHERE owner_id = 2 AND kind = 'memory'").fetchone()["id"]
    assert album_key_for_group(conn, 1, theirs) is None  # not owner 1's memory


def test_stored_signature_reflects_the_built_set(conn):
    _photo(conn, 1, caption="a")
    assert stored_signature(conn, 1) is None
    replace_memories(conn, 1, [Memory("M", "d.", [1], "sig-42")])
    assert stored_signature(conn, 1) == "sig-42"


def test_memory_kind_defaults_to_event_and_round_trips(conn):
    _photo(conn, 1); _photo(conn, 2)
    replace_memories(conn, 1, [
        Memory("A day at Borjomi", "…", [1, 2], "sig"),
        Memory("Waterfalls", "…", [1], "sig", kind="theme"),
    ])
    kinds = {m.title: m.kind for m in read_memories(conn, 1)}
    assert kinds == {"A day at Borjomi": "event", "Waterfalls": "theme"}


BEACH = "Beach day"


BEACH_TEXT = "A warm afternoon by the water."


WOODS = "Woods walk"


WOODS_TEXT = "Rain all day in the woods."


NOTE = "That was her first bike."


IDEA = "Tell it from the dog's side."


FILM_TITLE = "An old telling"


CHILD_TABLES = ("group_photos", "memory_presentations", "memory_notes", "memory_narrators",
                "memory_ideas", "narration_drafts")


def _photos(conn, photo_ids) -> None:
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the sea",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")


def _group_id(conn, title: str) -> int:
    return int(conn.execute("SELECT id FROM groups WHERE name = ?", (title,)).fetchone()["id"])


def _film(group_id: int) -> Presentation:
    return Presentation(group_id=group_id, language="en", signature=SIGNATURE,
                        timeline={"title": FILM_TITLE, "shots": [{"photo_id": 1}]},
                        music_key="aa/bb/aabb.wav", narration_key="cc/dd/ccdd.wav",
                        status="ready")


def _own_everything(conn, group_id: int) -> None:
    """A note, a film, an edited narration, a narrator choice and a film idea."""
    add_note(conn, group_id, 4.0, NOTE)
    save_presentation(conn, _film(group_id))
    conn.execute("INSERT INTO narration_drafts(group_id, language, draft_token, source_token,"
                 " revision, script_json, passages_json, updated_at)"
                 " VALUES (?, 'en', 'd', 's', 1, '{}', '[]', 'now')", (group_id,))
    conn.execute("INSERT INTO memory_narrators(group_id, language, preset_speaker)"
                 " VALUES (?, 'en', 'af_heart')", (group_id,))
    set_idea(conn, group_id, IDEA)


def _rows_of(conn, group_id: int) -> dict[str, int]:
    return {table: conn.execute(f"SELECT count(*) AS n FROM {table} WHERE group_id = ?",
                                (group_id,)).fetchone()["n"]
            for table in CHILD_TABLES}


def _fts_ids(conn, term: str) -> set[int]:
    return {int(row[0]) for row in conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (term,))}


def _photo_count(conn) -> int:
    return conn.execute("SELECT count(*) AS n FROM photos").fetchone()["n"]


def _two_memories(conn) -> tuple[int, int]:
    _photos(conn, (11, 12, 13, 14, 15))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE),
                                   Memory(WOODS, WOODS_TEXT, [13, 14, 15], SIGNATURE)])
    return _group_id(conn, BEACH), _group_id(conn, WOODS)


def test_deleting_a_memory_removes_it_its_films_notes_and_search_entry_but_keeps_photos(conn):
    _beach, woods = _two_memories(conn)
    _own_everything(conn, woods)
    assert all(_rows_of(conn, woods).values())
    photos_before = _photo_count(conn)

    deleted = delete_memory(conn, OWNER, woods)

    assert deleted is True
    assert conn.execute("SELECT 1 FROM groups WHERE id = ?", (woods,)).fetchone() is None
    assert _rows_of(conn, woods) == dict.fromkeys(CHILD_TABLES, 0)
    assert _fts_ids(conn, "rain") == set()
    assert find_memories(conn, OWNER, "rain") == []
    assert _photo_count(conn) == photos_before


def test_deleting_a_memory_keeps_a_shared_photo_in_the_other_memory(conn):
    _photos(conn, (11, 12, 13))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE),
                                   Memory(WOODS, WOODS_TEXT, [12, 13], SIGNATURE)])
    beach, woods = _group_id(conn, BEACH), _group_id(conn, WOODS)

    assert delete_memory(conn, OWNER, woods) is True

    assert photo_ids_for_group(conn, beach) == [11, 12]
    assert conn.execute("SELECT 1 FROM photos WHERE id = 12").fetchone() is not None


def test_deleting_one_memory_leaves_the_other_memory_and_the_tribute_as_they_were(conn):
    beach, woods = _two_memories(conn)
    _photos(conn, (21, 22))
    tribute = store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[22, 21],
                            person_id=7, person_name="Anna")
    for group_id in (beach, woods, tribute):
        _own_everything(conn, group_id)

    assert delete_memory(conn, OWNER, woods) is True

    stored = {memory.title: memory for memory in read_memories(conn, OWNER)}
    assert sorted(stored) == sorted([BEACH, CAKE_TITLE])
    assert (stored[BEACH].description, stored[BEACH].photo_ids) == (BEACH_TEXT, [11, 12])
    assert (stored[CAKE_TITLE].description, stored[CAKE_TITLE].photo_ids) == (CAKE_TEXT, [22, 21])
    assert stored[CAKE_TITLE].kind == "tribute"
    for group_id in (beach, tribute):
        assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
        assert read_presentation(conn, group_id, "en") is not None
        assert read_idea(conn, group_id) == IDEA
        assert _rows_of(conn, group_id) == {
            "group_photos": 2, "memory_presentations": 1, "memory_notes": 1,
            "memory_narrators": 1, "memory_ideas": 1, "narration_drafts": 1}
    assert _fts_ids(conn, "water") == {beach}
    assert _fts_ids(conn, "candle") == {tribute}


def test_deleting_the_same_memory_twice_deletes_it_once_and_then_says_no(conn):
    beach, woods = _two_memories(conn)

    first = delete_memory(conn, OWNER, woods)
    second = delete_memory(conn, OWNER, woods)

    assert (first, second) == (True, False)
    assert [memory.title for memory in read_memories(conn, OWNER)] == [BEACH]
    assert photo_ids_for_group(conn, beach) == [11, 12]


STRANGER = 2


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
