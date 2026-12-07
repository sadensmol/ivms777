"""TECH-67: a tribute is stored beside the memories (AC6), survives a memory rebuild
(AC8) and is retold as a tribute (AC11); TECH-89 AC10: a retold tribute keeps its own photos and
its story — design §6, §11."""

import re

from albums.memories_build import rebuild_memory
from albums.memory_store import (
    Memory,
    add_tribute,
    current_signature,
    memory_text,
    photo_ids_for_group,
    read_memories,
    replace_memories,
    stored_signature,
)
from feed.ideas import read_idea, set_idea
from feed.notes import add_note, read_notes
from feed.store import Presentation, read_presentation, save_presentation
from ingest.people import delete_person
from tests.factories import add_photo
from tests.test_tribute_qa import (
    ANNA,
    CAKE_RU,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    MODEL,
    OWNER,
    SIGNATURE,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
    stored_tributes,
)

BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
WOODS = "Woods walk"
WOODS_TEXT = "Rain all day in the woods."
OLD_TITLE = "An old telling"
OLD_TEXT = "Told before the new photos came."
NOTE = "That was her first bike."
STORY = "Her garden years: the hose, the roses and the summer she won every water fight."
IDEA = "A garden film, warm and silly."
_PICTURE = re.compile(r"\bpicture (\d+)\b")


def _photos(conn, photo_ids) -> None:
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the sea",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")


def _film(group_id: int) -> Presentation:
    return Presentation(group_id=group_id, language="en", signature=SIGNATURE,
                        timeline={"title": OLD_TITLE, "shots": [{"photo_id": 1}]},
                        music_key="aa/bb/aabb.wav", narration_key="cc/dd/ccdd.wav",
                        status="ready")


def _fts_ids(conn, term: str) -> set[int]:
    return {int(row[0]) for row in conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (term,))}


# --- AC6: one tribute is added without touching the memories ----------------------------


def test_adding_a_tribute_stores_it_beside_the_memories(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    _photos(conn, (11, 12))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE)])
    beach_id = conn.execute("SELECT id FROM groups WHERE name = ?", (BEACH,)).fetchone()["id"]
    tribute = Memory(CAKE_TITLE, CAKE_TEXT, [3, 1, 2], SIGNATURE, kind="tribute",
                     texts={"ru": CAKE_RU}, person_id=anna, person_name=ANNA)

    group_id = add_tribute(conn, OWNER, tribute)

    assert group_id > 0 and group_id != beach_id
    assert photo_ids_for_group(conn, group_id) == [3, 1, 2]
    assert stored_tributes(conn)[group_id]["person_id"] == anna
    stored = {memory.title: memory for memory in read_memories(conn, OWNER)}
    assert stored[CAKE_TITLE].kind == "tribute"
    assert (stored[CAKE_TITLE].person_id, stored[CAKE_TITLE].person_name) == (anna, ANNA)
    assert memory_text(conn, group_id, "ru") == CAKE_RU
    assert _fts_ids(conn, "candle") == {group_id}
    assert stored[BEACH].photo_ids == [11, 12]
    assert conn.execute("SELECT id FROM groups WHERE name = ?", (BEACH,)).fetchone()["id"] == beach_id


# --- AC8: Rebuild memories keeps every tribute ------------------------------------------


def test_rebuilding_the_memories_keeps_the_tribute_its_notes_and_its_films(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    _photos(conn, (11, 12, 13, 14))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE)])
    group_id = store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[3, 1, 2],
                             person_id=anna, person_name=ANNA)
    add_note(conn, group_id, 4.0, NOTE)
    save_presentation(conn, _film(group_id))

    replace_memories(conn, OWNER, [Memory(WOODS, WOODS_TEXT, [13, 14], SIGNATURE)])

    assert list(stored_tributes(conn)) == [group_id]
    assert photo_ids_for_group(conn, group_id) == [3, 1, 2]
    assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
    assert read_presentation(conn, group_id, "en") is not None
    assert _fts_ids(conn, "candle") == {group_id}
    assert sorted(memory.title for memory in read_memories(conn, OWNER)) == [CAKE_TITLE, WOODS]


def test_a_tribute_does_not_make_unbuilt_memories_look_fresh(conn):
    # No memory was ever built, so the memories are stale. A tribute written against the
    # current library must not answer for them.
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[1, 2, 3],
                  person_id=anna, person_name=ANNA, signature=current_signature(conn, OWNER))

    assert stored_signature(conn, OWNER) != current_signature(conn, OWNER)


# --- AC11: Retell of a tribute ----------------------------------------------------------


def test_retelling_a_tribute_keeps_its_photos_and_story_in_place(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    group_id = store_tribute(conn, title=OLD_TITLE, description=OLD_TEXT, photo_ids=[1, 2],
                             person_id=anna, person_name=ANNA)
    conn.execute("UPDATE groups SET params = json_set(params, '$.prompt', ?) WHERE id = ?",
                 (STORY, group_id))
    set_idea(conn, group_id, IDEA)
    add_note(conn, group_id, 4.0, NOTE)
    save_presentation(conn, _film(group_id))
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [2, 1])},
                         russian={CAKE_TITLE: CAKE_RU})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert set(_PICTURE.findall(model.writing_prompts[0])) == {"1", "2"}
    assert STORY in model.writing_prompts[0]
    assert photo_ids_for_group(conn, group_id) == [2, 1]
    row = conn.execute("SELECT name FROM groups WHERE id = ?", (group_id,)).fetchone()
    assert row["name"] == CAKE_TITLE
    params = stored_tributes(conn)[group_id]
    assert (params["person_id"], params["person_name"]) == (anna, ANNA)
    assert params.get("prompt") == STORY
    assert read_idea(conn, group_id) == IDEA
    assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
    assert read_presentation(conn, group_id, "en") is None


def test_retelling_a_tribute_of_a_deleted_person_keeps_its_photos_and_name(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    group_id = store_tribute(conn, title=OLD_TITLE, description=OLD_TEXT, photo_ids=[1, 2],
                             person_id=anna, person_name=ANNA)
    delete_person(conn, OWNER, anna)
    model = TributeModel({ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [2, 1])})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert ANNA in model.writing_prompts[0]
    assert sorted(photo_ids_for_group(conn, group_id)) == [1, 2]
    name = conn.execute("SELECT name FROM groups WHERE id = ?", (group_id,)).fetchone()["name"]
    assert ANNA in name
    assert stored_tributes(conn)[group_id]["person_name"] == ANNA

