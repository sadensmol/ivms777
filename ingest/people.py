"""People and their face groups (design §6, §13): a person is a `people` row of the owner.
A saved voice and a face group each belong to one person.

Every query is scoped to the owner. A person, group or face of another owner reads as missing.
"""

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from i18n import UserMessage

if TYPE_CHECKING:
    from feed.saved_voices import SavedVoice

DEFAULT_MIN_FACES = 2
NAME_MAX = 80


class PersonError(UserMessage):
    """A refusal shown to the user, in the UI language (design §13.2)."""


class PersonNameTaken(PersonError):
    """Another person of the owner has this name; the route answers 409."""


class PersonHasVoices(PersonError):
    """The person still owns a saved voice, one being deleted included; the route answers 409."""


class PersonNotFound(PersonError):
    """No such person for this owner; the route answers 404."""


class Relation(StrEnum):
    """Who a person is to the owner (design §6): the owner themselves, or one relation to them."""

    ME = "me"
    WIFE = "wife"
    HUSBAND = "husband"
    SON = "son"
    DAUGHTER = "daughter"
    MOTHER = "mother"
    FATHER = "father"
    BROTHER = "brother"
    SISTER = "sister"
    GRANDMOTHER = "grandmother"
    GRANDFATHER = "grandfather"
    GRANDSON = "grandson"
    GRANDDAUGHTER = "granddaughter"
    AUNT = "aunt"
    UNCLE = "uncle"
    NIECE = "niece"
    NEPHEW = "nephew"
    FRIEND = "friend"


# A stored value outside the list (written by a newer or a hand-edited database) reads as none.
_RELATIONS = {relation.value: relation for relation in Relation}


@dataclass(frozen=True, slots=True, kw_only=True)
class Person:
    id: int
    name: str
    voice_names: tuple[str, ...]
    face_count: int
    nickname: str | None = None
    relation: Relation | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupFace:
    id: int
    photo_id: int
    pinned: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class FaceGroup:
    id: int
    person_id: int | None
    person_name: str | None
    face_count: int
    faces: tuple[GroupFace, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class PhotoFace:
    """One face of a photo: its box (x, y, w, h in 0..1 of the upright image), the size of its
    group and the person of that group, if any."""

    id: int
    box: tuple[float, float, float, float]
    group_id: int | None
    group_size: int
    person_id: int | None
    person_name: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute("ROLLBACK")


def _people(conn: sqlite3.Connection, owner_id: int, person_id: int | None = None) -> list[Person]:
    where, args = "pe.owner_id = ?", [owner_id]
    if person_id is not None:
        where, args = f"{where} AND pe.id = ?", [owner_id, person_id]
    rows = conn.execute(
        "SELECT pe.id, pe.name, pe.nickname, pe.relation,"
        " (SELECT COUNT(*) FROM faces f JOIN face_groups g ON g.id = f.group_id"
        "  WHERE g.person_id = pe.id AND g.owner_id = pe.owner_id) AS face_count"
        f" FROM people pe WHERE {where}",
        args,
    ).fetchall()
    voices: dict[int, list[str]] = {}
    for row in conn.execute(
        "SELECT v.person_id, v.name FROM saved_voices v JOIN people pe ON pe.id = v.person_id"
        f" WHERE {where} AND v.owner_id = pe.owner_id",
        args,
    ):
        voices.setdefault(row["person_id"], []).append(row["name"])
    people = [
        Person(
            id=row["id"],
            name=row["name"],
            voice_names=tuple(sorted(voices.get(row["id"], []), key=str.casefold)),
            face_count=row["face_count"],
            nickname=row["nickname"],
            relation=_RELATIONS.get(row["relation"]),
        )
        for row in rows
    ]
    # Python, not COLLATE NOCASE: SQLite folds ASCII only, and names are often Cyrillic.
    return sorted(people, key=lambda person: (person.name.casefold(), person.id))


def list_people(conn: sqlite3.Connection, owner_id: int) -> list[Person]:
    """Every person of the owner, by name."""
    return _people(conn, owner_id)


def me_person(conn: sqlite3.Connection, owner_id: int) -> Person | None:
    """The owner's person marked "me", if any."""
    row = conn.execute(
        "SELECT id FROM people WHERE owner_id = ? AND relation = ?", (owner_id, Relation.ME.value)
    ).fetchone()
    return get_person(conn, owner_id, row["id"]) if row is not None else None


def relations_by_name(conn: sqlite3.Connection, owner_id: int) -> dict[str, Relation]:
    """Each person of the owner who is "me" or has a relation to me, by name."""
    found: dict[str, Relation] = {}
    for row in conn.execute(
        "SELECT name, relation FROM people WHERE owner_id = ? AND relation IS NOT NULL",
        (owner_id,),
    ):
        relation = _RELATIONS.get(row["relation"])
        if relation is not None:
            found[row["name"]] = relation
    return found


def relations_by_person(conn: sqlite3.Connection, owner_id: int) -> dict[int, Relation]:
    """Each person of the owner who is "me" or has a relation to me, by person id: a film
    name is not unique, a person id is (§11.1)."""
    found: dict[int, Relation] = {}
    for row in conn.execute(
        "SELECT id, relation FROM people WHERE owner_id = ? AND relation IS NOT NULL",
        (owner_id,),
    ):
        relation = _RELATIONS.get(row["relation"])
        if relation is not None:
            found[row["id"]] = relation
    return found


def get_person(conn: sqlite3.Connection, owner_id: int, person_id: int) -> Person | None:
    found = _people(conn, owner_id, person_id)
    return found[0] if found else None


def _clean_name(name: str) -> str:
    clean = name.strip()
    if not clean:
        raise PersonError("Give the person a name.")
    if len(clean) > NAME_MAX:
        raise PersonError("A person's name can have at most {limit} characters.", limit=NAME_MAX)
    return clean


def _check_name_free(
    conn: sqlite3.Connection, owner_id: int, name: str, own_id: int | None = None
) -> None:
    """Unique per owner by `casefold()`: the table's UNIQUE is case-sensitive, so the
    real check is here, under the caller's write lock."""
    folded = name.casefold()
    for row in conn.execute("SELECT id, name FROM people WHERE owner_id = ?", (owner_id,)):
        if row["id"] != own_id and row["name"].casefold() == folded:
            raise PersonNameTaken("A person named «{name}» already exists.", name=row["name"])


def _person_exists(conn: sqlite3.Connection, owner_id: int, person_id: int) -> bool:
    found = conn.execute(
        "SELECT 1 FROM people WHERE id = ? AND owner_id = ?", (person_id, owner_id)
    ).fetchone()
    return found is not None


def insert_person(conn: sqlite3.Connection, owner_id: int, name: str) -> int:
    """Add a person inside the caller's write transaction (`BEGIN IMMEDIATE`) and return its
    id. An empty, too long or taken name raises `PersonError`."""
    clean = _clean_name(name)
    _check_name_free(conn, owner_id, clean)
    cursor = conn.execute(
        "INSERT INTO people(owner_id, name, created_at) VALUES (?, ?, ?)",
        (owner_id, clean, _now()),
    )
    return int(cursor.lastrowid or 0)


def check_person(conn: sqlite3.Connection, owner_id: int, person_id: int) -> None:
    """Inside the caller's write transaction: raise `PersonNotFound` unless the owner has
    this person."""
    if not _person_exists(conn, owner_id, person_id):
        raise PersonNotFound("This person does not exist.")


def create_person(conn: sqlite3.Connection, owner_id: int, name: str) -> Person:
    """An empty, too long or taken name raises `PersonError`, and nothing is written."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        person_id = insert_person(conn, owner_id, name)
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return Person(id=person_id, name=name.strip(), voice_names=(), face_count=0)


def film_name(name: str, nickname: str | None) -> str:
    """What a film calls the person: the nickname, else the first word of the name. A film
    never calls anyone by the surname (design §11.1)."""
    if nickname and nickname.strip():
        return nickname.strip()
    words = name.split()
    return words[0] if words else ""


def set_nickname(conn: sqlite3.Connection, owner_id: int, person_id: int, nickname: str) -> Person:
    """An empty nickname clears it. A missing person raises `PersonNotFound`; a too long
    nickname `PersonError`."""
    clean = nickname.strip()
    if len(clean) > NAME_MAX:
        raise PersonError("A nickname can have at most {limit} characters.", limit=NAME_MAX)
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_person(conn, owner_id, person_id)
        conn.execute(
            "UPDATE people SET nickname = ?, updated_at = ? WHERE id = ?",
            (clean or None, _now(), person_id),
        )
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    person = get_person(conn, owner_id, person_id)
    assert person is not None  # checked under the lock a moment ago; only delete_person deletes
    return person


def rename_person(conn: sqlite3.Connection, owner_id: int, person_id: int, name: str) -> Person:
    """A missing person raises `PersonNotFound`; an empty, too long or taken name `PersonError`."""
    clean = _clean_name(name)
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_person(conn, owner_id, person_id)
        _check_name_free(conn, owner_id, clean, own_id=person_id)
        conn.execute(
            "UPDATE people SET name = ?, updated_at = ? WHERE id = ?", (clean, _now(), person_id)
        )
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    person = get_person(conn, owner_id, person_id)
    assert person is not None  # renamed under the lock a moment ago; only delete_person deletes
    return person


def set_relation(
    conn: sqlite3.Connection, owner_id: int, person_id: int, relation: Relation | None
) -> Person:
    """Set who the person is to the owner, None for nothing. `Relation.ME` moves "me" from
    the owner's other person, who is left with no relation. A missing person raises
    `PersonNotFound`, and nothing is written."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_person(conn, owner_id, person_id)
        if relation is Relation.ME:
            conn.execute(
                "UPDATE people SET relation = NULL, updated_at = ?"
                " WHERE owner_id = ? AND relation = ? AND id != ?",
                (_now(), owner_id, Relation.ME.value, person_id),
            )
        conn.execute(
            "UPDATE people SET relation = ?, updated_at = ? WHERE id = ?",
            (relation.value if relation is not None else None, _now(), person_id),
        )
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    person = get_person(conn, owner_id, person_id)
    assert person is not None  # set under the lock a moment ago; only delete_person deletes
    return person


def delete_person(conn: sqlite3.Connection, owner_id: int, person_id: int) -> None:
    """Delete the person; the foreign key returns their face groups to "Faces to name". No
    photo, face or voice is deleted. Refused with `PersonHasVoices` while a voice row names
    them, one being deleted included. A missing person raises `PersonNotFound`."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_person(conn, owner_id, person_id)
        voice = conn.execute(
            "SELECT name FROM saved_voices WHERE person_id = ? ORDER BY id LIMIT 1", (person_id,)
        ).fetchone()
        if voice is not None:
            raise PersonHasVoices(
                "This person still has the voice «{name}». Move or delete it first.",
                name=voice["name"],
            )
        conn.execute("DELETE FROM people WHERE id = ? AND owner_id = ?", (person_id, owner_id))
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")


def person_voices(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list["SavedVoice"]:
    """The person's saved voices, by name; pending ones too, with `deleting=True`."""
    # feed.saved_voices reaches feed.signals, which imports this module: a cycle at import time.
    from feed import saved_voices

    return [v for v in saved_voices.list_voices(conn, owner_id) if v.person_id == person_id]


def person_photos(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list[int]:
    """The ids of the owner's photos that hold a face of the person, each once, the oldest
    shot first; a photo with no shot time comes last."""
    return [
        row["id"]
        for row in conn.execute(
            "SELECT DISTINCT p.id, p.shot_at FROM photos p"
            " JOIN faces f ON f.photo_id = p.id JOIN face_groups g ON g.id = f.group_id"
            " WHERE p.owner_id = ? AND g.owner_id = ? AND g.person_id = ?"
            " ORDER BY p.shot_at IS NULL, p.shot_at, p.id",
            (owner_id, owner_id, person_id),
        )
    ]


def _groups(conn: sqlite3.Connection, rows: Sequence[sqlite3.Row]) -> list[FaceGroup]:
    """Each group row (`id`, `person_id`, `person_name`) with its faces, in row order."""
    if not rows:
        return []
    faces: dict[int, list[GroupFace]] = {row["id"]: [] for row in rows}
    for face in conn.execute(
        "SELECT id, photo_id, pinned, group_id FROM faces"
        " WHERE group_id IN (SELECT value FROM json_each(?)) ORDER BY id",
        (json.dumps(list(faces)),),
    ):
        faces[face["group_id"]].append(
            GroupFace(id=face["id"], photo_id=face["photo_id"], pinned=bool(face["pinned"]))
        )
    return [
        FaceGroup(
            id=row["id"],
            person_id=row["person_id"],
            person_name=row["person_name"],
            face_count=len(faces[row["id"]]),
            faces=tuple(faces[row["id"]]),
        )
        for row in rows
    ]


_GROUP_SELECT = (
    "SELECT g.id, g.person_id, pe.name AS person_name FROM face_groups g"
    " LEFT JOIN people pe ON pe.id = g.person_id"
)


def groups_to_name(
    conn: sqlite3.Connection, owner_id: int, *, min_faces: int = DEFAULT_MIN_FACES
) -> list[FaceGroup]:
    """Groups with no person ("Faces to name"), the largest first: each one with at least
    `min_faces` faces, and each one holding a face the owner released ("Not this person")
    whatever its size, so a released face can still be named."""
    rows = conn.execute(
        "SELECT g.id, g.person_id, NULL AS person_name FROM face_groups g"
        " JOIN faces f ON f.group_id = g.id"
        " WHERE g.owner_id = ? AND g.person_id IS NULL"
        " GROUP BY g.id HAVING COUNT(*) >= ? OR MAX(f.pinned) = 1"
        " ORDER BY COUNT(*) DESC, g.id",
        (owner_id, min_faces),
    ).fetchall()
    return _groups(conn, rows)


def group_detail(conn: sqlite3.Connection, owner_id: int, group_id: int) -> FaceGroup | None:
    row = conn.execute(
        f"{_GROUP_SELECT} WHERE g.id = ? AND g.owner_id = ?", (group_id, owner_id)
    ).fetchone()
    if row is None:
        return None
    return _groups(conn, [row])[0]


def _set_person(
    conn: sqlite3.Connection, owner_id: int, group_id: int, person_id: int | None
) -> None:
    conn.execute(
        "UPDATE face_groups SET person_id = ?, updated_at = ? WHERE id = ? AND owner_id = ?",
        (person_id, _now(), group_id, owner_id),
    )


def _group_exists(conn: sqlite3.Connection, owner_id: int, group_id: int) -> bool:
    found = conn.execute(
        "SELECT 1 FROM face_groups WHERE id = ? AND owner_id = ?", (group_id, owner_id)
    ).fetchone()
    return found is not None


def assign_group(
    conn: sqlite3.Connection, owner_id: int, group_id: int, person_id: int
) -> FaceGroup | None:
    """Attach the group to the owner's person. None when the group or the person is missing."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        if not (
            _group_exists(conn, owner_id, group_id) and _person_exists(conn, owner_id, person_id)
        ):
            conn.execute("ROLLBACK")
            return None
        _set_person(conn, owner_id, group_id, person_id)
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return group_detail(conn, owner_id, group_id)


def create_person_for_group(
    conn: sqlite3.Connection, owner_id: int, group_id: int, name: str
) -> FaceGroup | None:
    """Create a person named `name` (a `people` row only, never a voice) and attach the group
    to them. An empty, too long or taken name raises `PersonError`, and nothing is written.
    None when the group is missing."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        if not _group_exists(conn, owner_id, group_id):
            conn.execute("ROLLBACK")
            return None
        _set_person(conn, owner_id, group_id, insert_person(conn, owner_id, name))
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return group_detail(conn, owner_id, group_id)


def release_face(conn: sqlite3.Connection, owner_id: int, face_id: int) -> FaceGroup | None:
    """Not this person: move the face into a new pinned group of its own. Returns that
    group; None when the face is missing. The old group is deleted when it is left empty."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        face = _shown_face(conn, owner_id, face_id)
        if face is None:
            conn.execute("ROLLBACK")
            return None
        new_group = conn.execute(
            "INSERT INTO face_groups(owner_id, person_id, created_at) VALUES (?, NULL, ?)",
            (owner_id, _now()),
        ).lastrowid
        conn.execute("UPDATE faces SET group_id = ?, pinned = 1 WHERE id = ?", (new_group, face_id))
        _delete_if_empty(conn, face["group_id"])
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return group_detail(conn, owner_id, int(new_group))


def _shown_face(conn: sqlite3.Connection, owner_id: int, face_id: int) -> sqlite3.Row | None:
    """The owner's face that is not hidden (`group_id`, `group_size`), else None."""
    row: sqlite3.Row | None = conn.execute(
        "SELECT f.group_id, (SELECT COUNT(*) FROM faces x WHERE x.group_id = f.group_id)"
        " AS group_size FROM faces f JOIN photos p ON p.id = f.photo_id"
        " WHERE f.id = ? AND p.owner_id = ? AND f.dismissed = 0",
        (face_id, owner_id),
    ).fetchone()
    return row


def _delete_if_empty(conn: sqlite3.Connection, group_id: int | None) -> None:
    if group_id is None:
        return
    conn.execute(
        "DELETE FROM face_groups WHERE id = ?"
        " AND NOT EXISTS (SELECT 1 FROM faces WHERE group_id = face_groups.id)",
        (group_id,),
    )


def _largest_group(conn: sqlite3.Connection, owner_id: int, person_id: int) -> int | None:
    row = conn.execute(
        "SELECT g.id FROM face_groups g LEFT JOIN faces f ON f.group_id = g.id"
        " WHERE g.owner_id = ? AND g.person_id = ?"
        " GROUP BY g.id ORDER BY COUNT(f.id) DESC, g.id LIMIT 1",
        (owner_id, person_id),
    ).fetchone()
    return None if row is None else int(row["id"])


def link_face(
    conn: sqlite3.Connection, owner_id: int, face_id: int, person_id: int
) -> FaceGroup | None:
    """Move this one face to the owner's person: pinned, into the person's largest group, or
    a new group of that person when they have none; a face alone in its group attaches its
    group instead. An emptied group is deleted. Returns the face's group now; None when the
    face (or a hidden one) or the person is missing."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        face = _shown_face(conn, owner_id, face_id)
        if face is None or not _person_exists(conn, owner_id, person_id):
            conn.execute("ROLLBACK")
            return None
        if face["group_id"] is not None and face["group_size"] == 1:
            group_id = int(face["group_id"])
            _set_person(conn, owner_id, group_id, person_id)
        else:
            target = _largest_group(conn, owner_id, person_id)
            if target is None:
                target = int(
                    conn.execute(
                        "INSERT INTO face_groups(owner_id, person_id, created_at) VALUES (?, ?, ?)",
                        (owner_id, person_id, _now()),
                    ).lastrowid
                    or 0
                )
            group_id = target
            conn.execute(
                "UPDATE faces SET group_id = ?, pinned = 1 WHERE id = ?", (group_id, face_id)
            )
            _delete_if_empty(conn, face["group_id"])
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return group_detail(conn, owner_id, group_id)


def dismiss_face(conn: sqlite3.Connection, owner_id: int, face_id: int) -> bool:
    """Delete face: hide the face for good, out of its group; an emptied group is deleted.
    The photo stays. False when the face is missing or hidden already."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        face = _shown_face(conn, owner_id, face_id)
        if face is None:
            conn.execute("ROLLBACK")
            return False
        conn.execute("UPDATE faces SET dismissed = 1, group_id = NULL WHERE id = ?", (face_id,))
        _delete_if_empty(conn, face["group_id"])
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return True


def photo_faces(conn: sqlite3.Connection, owner_id: int, photo_id: int) -> list[PhotoFace]:
    """The faces of the owner's photo, left to right by box, then by id."""
    return [
        PhotoFace(
            id=row["id"],
            box=(row["box_x"], row["box_y"], row["box_w"], row["box_h"]),
            group_id=row["group_id"],
            group_size=row["group_size"],
            person_id=row["person_id"],
            person_name=row["person_name"],
        )
        for row in conn.execute(
            "SELECT f.id, f.box_x, f.box_y, f.box_w, f.box_h, g.id AS group_id,"
            " g.person_id, pe.name AS person_name,"
            " (SELECT COUNT(*) FROM faces x WHERE x.group_id = g.id) AS group_size"
            " FROM faces f JOIN photos p ON p.id = f.photo_id"
            " LEFT JOIN face_groups g ON g.id = f.group_id AND g.owner_id = p.owner_id"
            " LEFT JOIN people pe ON pe.id = g.person_id"
            " WHERE p.id = ? AND p.owner_id = ? AND f.dismissed = 0 ORDER BY f.box_x, f.id",
            (photo_id, owner_id),
        )
    ]


def _face_group_on_photo(
    conn: sqlite3.Connection, owner_id: int, photo_id: int, face_id: int
) -> sqlite3.Row | None:
    """The face's row (`group_id`) when the face is on the owner's photo, else None."""
    row: sqlite3.Row | None = conn.execute(
        "SELECT f.group_id FROM faces f JOIN photos p ON p.id = f.photo_id"
        " WHERE f.id = ? AND f.photo_id = ? AND p.owner_id = ? AND f.dismissed = 0",
        (face_id, photo_id, owner_id),
    ).fetchone()
    return row


def _own_group(conn: sqlite3.Connection, owner_id: int, face_id: int, group_id: int | None) -> int:
    """The face's group; a face with no group gets a new group of its own first."""
    if group_id is not None:
        return group_id
    new_group = int(
        conn.execute(
            "INSERT INTO face_groups(owner_id, person_id, created_at) VALUES (?, NULL, ?)",
            (owner_id, _now()),
        ).lastrowid
        or 0
    )
    conn.execute("UPDATE faces SET group_id = ? WHERE id = ?", (new_group, face_id))
    return new_group


def assign_face(
    conn: sqlite3.Connection, owner_id: int, photo_id: int, face_id: int, person_id: int
) -> PhotoFace | None:
    """Attach the group of the photo's face to the owner's person; a face with no group gets
    a group of its own first. None when the photo, the face or the person is missing."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        face = _face_group_on_photo(conn, owner_id, photo_id, face_id)
        if face is None or not _person_exists(conn, owner_id, person_id):
            conn.execute("ROLLBACK")
            return None
        group_id = _own_group(conn, owner_id, face_id, face["group_id"])
        _set_person(conn, owner_id, group_id, person_id)
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return next((f for f in photo_faces(conn, owner_id, photo_id) if f.id == face_id), None)


def create_person_for_face(
    conn: sqlite3.Connection, owner_id: int, photo_id: int, face_id: int, name: str
) -> PhotoFace | None:
    """Create a person named `name` (never a voice) and attach the group of the photo's face to
    them. A bad or taken name raises `PersonError`, and nothing is written. None when the photo
    or the face is missing."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        face = _face_group_on_photo(conn, owner_id, photo_id, face_id)
        if face is None:
            conn.execute("ROLLBACK")
            return None
        person_id = insert_person(conn, owner_id, name)
        group_id = _own_group(conn, owner_id, face_id, face["group_id"])
        _set_person(conn, owner_id, group_id, person_id)
    except BaseException:
        _rollback(conn)
        raise
    conn.execute("COMMIT")
    return next((f for f in photo_faces(conn, owner_id, photo_id) if f.id == face_id), None)


def unassign_group(conn: sqlite3.Connection, owner_id: int, group_id: int) -> FaceGroup | None:
    """Detach the group from its person, back to "Faces to name"."""
    if group_detail(conn, owner_id, group_id) is None:
        return None
    _set_person(conn, owner_id, group_id, None)
    return group_detail(conn, owner_id, group_id)


def person_groups(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list[FaceGroup]:
    rows = conn.execute(
        f"{_GROUP_SELECT} WHERE g.owner_id = ? AND g.person_id = ? ORDER BY g.id",
        (owner_id, person_id),
    ).fetchall()
    return _groups(conn, rows)


def people_in_photos(
    conn: sqlite3.Connection, owner_id: int, photo_ids: Sequence[int]
) -> dict[int, list[str]]:
    """Per photo, the names of the people recognised in it, each name once, by name.
    A photo with no named face is not a key."""
    found: dict[int, list[str]] = {}
    for row in conn.execute(
        "SELECT DISTINCT f.photo_id, pe.name FROM faces f"
        " JOIN face_groups g ON g.id = f.group_id"
        " JOIN people pe ON pe.id = g.person_id"
        " WHERE g.owner_id = ? AND f.photo_id IN (SELECT value FROM json_each(?))"
        " ORDER BY f.photo_id, pe.name COLLATE NOCASE",
        (owner_id, json.dumps(list(photo_ids))),
    ):
        found.setdefault(row["photo_id"], []).append(row["name"])
    return found


def film_names_in_photos(
    conn: sqlite3.Connection, owner_id: int, photo_ids: Sequence[int]
) -> dict[int, list[tuple[int, str]]]:
    """Per photo, `(person id, film name)` of each person recognised in it, each person
    once, by name. Two people can share a film name ("Анна Иванова" and "Анна Смирнова"
    are both "Анна"), so the id says which one is which (§11.1). A photo with no named face
    is not a key."""
    found: dict[int, list[tuple[int, str]]] = {}
    for row in conn.execute(
        "SELECT DISTINCT f.photo_id, pe.id, pe.name, pe.nickname FROM faces f"
        " JOIN face_groups g ON g.id = f.group_id"
        " JOIN people pe ON pe.id = g.person_id"
        " WHERE g.owner_id = ? AND f.photo_id IN (SELECT value FROM json_each(?))"
        " ORDER BY f.photo_id, pe.name COLLATE NOCASE",
        (owner_id, json.dumps(list(photo_ids))),
    ):
        found.setdefault(row["photo_id"], []).append(
            (row["id"], film_name(row["name"], row["nickname"])))
    return found


def prune_empty_groups(conn: sqlite3.Connection, owner_id: int) -> int:
    """Delete the owner's groups that hold no face. Returns the number deleted."""
    cursor = conn.execute(
        "DELETE FROM face_groups WHERE owner_id = ?"
        " AND NOT EXISTS (SELECT 1 FROM faces WHERE group_id = face_groups.id)",
        (owner_id,),
    )
    return cursor.rowcount
