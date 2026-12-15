"""TECH-76: who a person is to the owner — "me" or one relation (design §6). One "me" per
owner, also for a write outside the app code; the migration adds the relation to an
existing database; deleting a marked person works as before."""

import sqlite3

import pytest

from db.connection import connect, migrate
from feed.saved_voices import create_voice
from ingest.people import (
    PersonNotFound,
    Relation,
    delete_person,
    get_person,
    me_person,
    relations_by_name,
    set_relation,
)
from tests.factories import add_face, add_face_group, add_person, add_photo

OWNER = 1
OTHER_OWNER = 2
MISSING_ID = 999_999
SERGEY = "Sergey"
ANNA = "Anna"
MAX = "Max"
NOW = "2026-01-01T00:00:00"


def _me_id(conn, owner_id: int) -> int | None:
    me = me_person(conn, owner_id)
    return me.id if me is not None else None


def _relation_in_db(conn, person_id: int) -> str | None:
    return conn.execute("SELECT relation FROM people WHERE id = ?", (person_id,)).fetchone()[0]


# --- AC1: mark and clear "me" ------------------------------------------------------------


def test_marking_a_person_as_me_and_clearing_it(conn):
    sergey = add_person(conn, name=SERGEY)

    marked = set_relation(conn, OWNER, sergey, Relation.ME)

    assert marked.relation is Relation.ME
    assert get_person(conn, OWNER, sergey).relation is Relation.ME
    assert _me_id(conn, OWNER) == sergey

    cleared = set_relation(conn, OWNER, sergey, None)

    assert cleared.relation is None
    assert get_person(conn, OWNER, sergey).relation is None
    assert me_person(conn, OWNER) is None


# --- AC2: at most one "me" per owner -----------------------------------------------------


def test_marking_another_person_as_me_moves_me_and_drops_the_old_relation(conn):
    sergey = add_person(conn, name=SERGEY)
    anna = add_person(conn, name=ANNA)
    set_relation(conn, OWNER, sergey, Relation.ME)

    set_relation(conn, OWNER, anna, Relation.ME)

    assert get_person(conn, OWNER, anna).relation is Relation.ME
    assert get_person(conn, OWNER, sergey).relation is None
    assert _me_id(conn, OWNER) == anna
    assert _relation_in_db(conn, sergey) is None


def test_marking_the_same_person_as_me_twice_keeps_them_me(conn):
    sergey = add_person(conn, name=SERGEY)

    set_relation(conn, OWNER, sergey, Relation.ME)
    set_relation(conn, OWNER, sergey, Relation.ME)

    assert get_person(conn, OWNER, sergey).relation is Relation.ME
    assert _me_id(conn, OWNER) == sergey


def test_the_database_refuses_a_second_me_of_one_owner_written_outside_the_app(conn):
    sergey = add_person(conn, name=SERGEY)
    anna = add_person(conn, name=ANNA)
    theirs = add_person(conn, owner_id=OTHER_OWNER, name=MAX)
    conn.execute("UPDATE people SET relation = 'me' WHERE id = ?", (sergey,))

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE people SET relation = 'me' WHERE id = ?", (anna,))

    conn.execute("UPDATE people SET relation = 'me' WHERE id = ?", (theirs,))
    assert _relation_in_db(conn, anna) is None
    assert _relation_in_db(conn, theirs) == "me"


# --- AC3: one relation to me -------------------------------------------------------------


def test_relations_by_name_lists_each_of_the_owners_people_with_a_relation(conn):
    sergey = add_person(conn, name=SERGEY)
    anna = add_person(conn, name=ANNA)
    add_person(conn, name=MAX)
    theirs = add_person(conn, owner_id=OTHER_OWNER, name="Zebediah")
    set_relation(conn, OWNER, sergey, Relation.ME)
    set_relation(conn, OWNER, anna, Relation.WIFE)
    set_relation(conn, OTHER_OWNER, theirs, Relation.SON)

    assert relations_by_name(conn, OWNER) == {SERGEY: Relation.ME, ANNA: Relation.WIFE}


# --- AC4: missing or foreign person, per owner -------------------------------------------


def test_setting_a_relation_of_a_missing_person_raises_not_found(conn):
    with pytest.raises(PersonNotFound):
        set_relation(conn, OWNER, MISSING_ID, Relation.WIFE)


def test_setting_a_relation_of_another_owners_person_raises_and_changes_nothing(conn):
    theirs = add_person(conn, owner_id=OTHER_OWNER, name=MAX)

    with pytest.raises(PersonNotFound):
        set_relation(conn, OWNER, theirs, Relation.ME)

    assert _relation_in_db(conn, theirs) is None


def test_marking_me_leaves_another_owners_me_in_place(conn):
    theirs = add_person(conn, owner_id=OTHER_OWNER, name=SERGEY)
    mine = add_person(conn, name=ANNA)
    set_relation(conn, OTHER_OWNER, theirs, Relation.ME)

    set_relation(conn, OWNER, mine, Relation.ME)

    assert _me_id(conn, OWNER) == mine
    assert _me_id(conn, OTHER_OWNER) == theirs
    assert _relation_in_db(conn, theirs) == "me"


# --- AC5: the migration and delete -------------------------------------------------------


def _database_without_relation(tmp_path) -> sqlite3.Connection:
    """A database of the current version whose `people` table predates `relation`."""
    conn = connect(tmp_path / "before-relation.db")
    migrate(conn)
    for row in conn.execute(
        "SELECT type, name FROM sqlite_master WHERE tbl_name = 'people'"
        " AND type IN ('index', 'trigger') AND sql LIKE '%relation%'"
    ).fetchall():
        conn.execute(f"DROP {row['type'].upper()} {row['name']}")
    conn.execute("ALTER TABLE people DROP COLUMN relation")
    conn.executemany(
        "INSERT INTO people(id, owner_id, name, created_at) VALUES (?, ?, ?, ?)",
        [(1, OWNER, SERGEY, NOW), (2, OWNER, ANNA, NOW), (3, OTHER_OWNER, MAX, NOW)],
    )
    return conn


def test_the_migration_adds_the_relation_and_the_one_me_rule_to_an_existing_database(tmp_path):
    conn = _database_without_relation(tmp_path)

    migrate(conn)
    migrate(conn)

    rows = [tuple(row) for row in conn.execute(
        "SELECT id, owner_id, name, relation FROM people ORDER BY id")]
    assert rows == [(1, OWNER, SERGEY, None), (2, OWNER, ANNA, None), (3, OTHER_OWNER, MAX, None)]
    conn.execute("UPDATE people SET relation = 'me' WHERE id = 1")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE people SET relation = 'me' WHERE id = 2")
    conn.close()


def test_deleting_the_me_person_deletes_no_photo_face_or_voice(conn):
    sergey = add_person(conn, name=SERGEY)
    anna = add_person(conn, name=ANNA)
    group = add_face_group(conn, person_id=sergey)
    for photo_id in (1, 2):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg")
        add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))
    create_voice(conn, OWNER, "Anna's voice", person_id=anna)
    set_relation(conn, OWNER, sergey, Relation.ME)
    set_relation(conn, OWNER, anna, Relation.WIFE)
    assert get_person(conn, OWNER, sergey).relation is Relation.ME

    delete_person(conn, OWNER, sergey)

    assert get_person(conn, OWNER, sergey) is None
    assert me_person(conn, OWNER) is None
    assert get_person(conn, OWNER, anna).relation is Relation.WIFE
    counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
              for table in ("photos", "faces", "saved_voices", "face_groups")}
    assert counts == {"photos": 2, "faces": 2, "saved_voices": 1, "face_groups": 1}
    person_of_group = conn.execute(
        "SELECT person_id FROM face_groups WHERE id = ?", (group,)).fetchone()[0]
    assert person_of_group is None
