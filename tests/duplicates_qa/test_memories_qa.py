"""AC7, AC8: memories, tributes and films use main photos only (TECH-73)."""

import json

from albums.memories_build import rebuild_memory
from albums.memory_store import Memory, replace_memories
from albums.seeds import seed_candidates
from albums.tribute import tribute_candidates, tribute_photos
from feed.signals import read_signals
from inference.fakes import FakeInferenceClient
from tests.duplicates_qa.support import OWNER, library_photo, link
from tests.factories import add_face, add_face_group, add_person


def _keep(title: str) -> str:
    return json.dumps({"action": "answer", "keep": True, "title": title,
                       "description": f"{title}.", "drop_photo_ids": []})


def _day(conn, tag: str, hours: tuple[int, ...]) -> list[int]:
    return [library_photo(conn, f"{tag}{hour}", caption="a walk on the beach",
                          shot_at=f"2030-07-12T{hour:02d}:00:00") for hour in hours]


def _memory_id(conn, title: str) -> int:
    return conn.execute("SELECT id FROM groups WHERE name = ?", (title,)).fetchone()["id"]


def test_rebuild_memories_seeds_only_main_photos(conn):
    first, main, member, last = _day(conn, "a", (10, 11, 12, 13))
    link(conn, member, main)

    seeded = [photo_id for candidate in seed_candidates(conn, OWNER)
              for photo_id in candidate.photo_ids]

    assert sorted(seeded) == sorted([first, main, last])


def test_retell_tells_a_memory_without_its_near_duplicates(conn):
    first, main, member, last = _day(conn, "b", (10, 11, 12, 13))
    replace_memories(conn, OWNER, [Memory("Beach", "old", [first, main, member, last], "sig")])
    link(conn, member, main)

    memory = rebuild_memory(conn, FakeInferenceClient([_keep("Beach again")]), "planner",
                            OWNER, _memory_id(conn, "Beach"))

    assert memory is not None
    assert sorted(memory.photo_ids) == sorted([first, main, last])


def test_a_tribute_picks_and_counts_only_main_photos(conn):
    person = add_person(conn, name="Ann")
    faces = add_face_group(conn, person_id=person)
    main, member, other = _day(conn, "c", (10, 11, 15))
    for photo_id in (main, member, other):
        add_face(conn, photo_id=photo_id, group_id=faces, vector=(1.0, 0.0))
    link(conn, member, main)

    picked = tribute_photos(conn, OWNER, person)
    counted = {candidate.id: candidate.photos for candidate in tribute_candidates(conn, OWNER)}

    assert sorted(picked) == sorted([main, other])
    assert counted[person] == 2


def test_a_film_of_an_older_memory_skips_its_near_duplicates(conn):
    first, main, member = _day(conn, "d", (10, 11, 12))
    replace_memories(conn, OWNER, [Memory("Old", "built before", [first, main, member], "sig")])
    link(conn, member, main)

    shots = [signal.photo_id for signal in read_signals(conn, _memory_id(conn, "Old"))]

    assert sorted(shots) == sorted([first, main])


def test_a_film_skips_a_near_duplicate_whose_main_photo_is_not_in_the_memory(conn):
    first, member = _day(conn, "e", (10, 12))
    main = library_photo(conn, "e99", caption="a walk on the beach", shot_at="2030-08-01T10:00:00")
    replace_memories(conn, OWNER, [Memory("Partial", "built before", [first, member], "sig")])
    link(conn, member, main)

    shots = [signal.photo_id for signal in read_signals(conn, _memory_id(conn, "Partial"))]

    assert shots == [first]
