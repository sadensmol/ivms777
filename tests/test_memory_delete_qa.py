"""TECH-75: deleting one memory or tribute removes it and everything only it owns (AC3),
leaves every other memory as it was (AC4) and deletes an id only once (AC8) — design §6, §11."""

from albums.memory_store import (
    Memory,
    delete_memory,
    photo_ids_for_group,
    read_memories,
    replace_memories,
)
from chat.agent import find_memories
from feed.ideas import read_idea, set_idea
from feed.notes import add_note, read_notes
from feed.store import Presentation, read_presentation, save_presentation
from tests.factories import add_photo
from tests.test_tribute_qa import CAKE_TEXT, CAKE_TITLE, OWNER, SIGNATURE, store_tribute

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


# --- AC3: a delete removes the memory and what belongs only to it -----------------------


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


# --- AC4: every other memory and tribute stays as it was --------------------------------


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


# --- AC8: an id is deleted once -----------------------------------------------------------


def test_deleting_the_same_memory_twice_deletes_it_once_and_then_says_no(conn):
    beach, woods = _two_memories(conn)

    first = delete_memory(conn, OWNER, woods)
    second = delete_memory(conn, OWNER, woods)

    assert (first, second) == (True, False)
    assert [memory.title for memory in read_memories(conn, OWNER)] == [BEACH]
    assert photo_ids_for_group(conn, beach) == [11, 12]
