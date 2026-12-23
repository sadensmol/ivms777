"""The person filter (design §9, §13): a photo of a person holds a face whose face group is
attached to that person. One home for the filter clause, the sidebar counts and the match
of the owner's people names in a typed text, used by the library and chat alike."""

import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Words that ask for photos without saying what is in them; joiners between names.
_FILLER = frozenset({
    "photo", "photos", "picture", "pictures", "pic", "pics", "image", "images",
    "shot", "shots", "photograph", "photographs",
    "of", "with", "and", "me", "my", "show", "find", "all", "a", "an", "the", "please",
    "фото", "фотография", "фотографии", "фотки", "снимок", "снимки", "покажи", "мне",
    "мои", "все", "с", "и",
})

_MAX_SQLITE_INT = 2**63 - 1
_MAX_ID_DIGITS = len(str(_MAX_SQLITE_INT))


@dataclass(frozen=True, slots=True, kw_only=True)
class NamedPeople:
    person_ids: tuple[int, ...]
    names: tuple[str, ...]
    rest: str


@dataclass(frozen=True, slots=True, kw_only=True)
class PersonPhotos:
    id: int
    name: str
    photos: int


def people_in_text(conn: sqlite3.Connection, owner_id: int, text: str) -> NamedPeople:
    """The owner's people named in `text` (case-blind, whole words, the longest name first,
    each once), in the order they appear, and the text without their names."""
    people = conn.execute(
        "SELECT id, name FROM people WHERE owner_id = ?", (owner_id,)
    ).fetchall()
    found: list[tuple[int, int, str]] = []
    rest = text
    for row in sorted(people, key=lambda r: (-len(r["name"]), r["id"])):
        words = r"\s+".join(re.escape(word) for word in row["name"].split())
        if not words:
            continue
        pattern = re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)
        match = pattern.search(rest)
        if match is None:
            continue
        found.append((match.start(), row["id"], row["name"]))
        rest = pattern.sub(lambda m: " " * len(m.group(0)), rest)
    found.sort()
    return NamedPeople(
        person_ids=tuple(person_id for _, person_id, _ in found),
        names=tuple(name for _, _, name in found),
        rest=" ".join(rest.split()),
    )


def only_filler(text: str) -> bool:
    """True when `text` holds nothing but photo words, joiners and punctuation."""
    return all(word.casefold() in _FILLER for word in re.findall(r"\w+", text))


def person_filter(
    conn: sqlite3.Connection, owner_id: int, params: Mapping[str, str]
) -> list[int]:
    """The owner's person ids in the `person` param (`"<id>,<id>"`), each once; a
    non-numeric, out-of-range, unknown or another owner's id is dropped."""
    wanted: list[int] = []
    for part in (params.get("person") or "").split(","):
        part = part.strip()
        # isdigit() alone accepts "²", and SQLite raises on an int past its 64-bit range.
        if not (part.isascii() and part.isdigit()) or len(part) > _MAX_ID_DIGITS:
            continue
        person_id = int(part)
        if person_id <= _MAX_SQLITE_INT and person_id not in wanted:
            wanted.append(person_id)
    if not wanted:
        return []
    placeholders = ", ".join("?" for _ in wanted)
    known = {
        row["id"]
        for row in conn.execute(
            f"SELECT id FROM people WHERE owner_id = ? AND id IN ({placeholders})",
            (owner_id, *wanted),
        )
    }
    return [person_id for person_id in wanted if person_id in known]


def person_where(person_ids: Sequence[int]) -> tuple[str, list[object]]:
    """A WHERE fragment for splicing after `... FROM photos p WHERE ...`: the photo holds a
    face of every person."""
    fragment = (
        " AND EXISTS (SELECT 1 FROM faces pf JOIN face_groups pg ON pg.id = pf.group_id"
        " WHERE pf.photo_id = p.id AND pg.owner_id = p.owner_id AND pg.person_id = ?)"
    )
    return fragment * len(person_ids), list(person_ids)


def person_photo_counts(conn: sqlite3.Connection, owner_id: int) -> list[PersonPhotos]:
    """Each person of the owner who is in at least one photo, with the number of their
    photos, the most first, then by name."""
    rows = conn.execute(
        "SELECT pe.id AS id, pe.name AS name, COUNT(DISTINCT f.photo_id) AS photos"
        " FROM people pe"
        " JOIN face_groups g ON g.person_id = pe.id AND g.owner_id = pe.owner_id"
        " JOIN faces f ON f.group_id = g.id"
        " JOIN photos p ON p.id = f.photo_id AND p.owner_id = pe.owner_id"
        " WHERE pe.owner_id = ? GROUP BY pe.id, pe.name",
        (owner_id,),
    ).fetchall()
    counts = [PersonPhotos(id=r["id"], name=r["name"], photos=r["photos"]) for r in rows]
    # Python, not COLLATE NOCASE: SQLite folds ASCII only, and names are often Cyrillic.
    return sorted(counts, key=lambda c: (-c.photos, c.name.casefold(), c.id))


def photos_of_people(
    conn: sqlite3.Connection, owner_id: int, person_ids: Sequence[int]
) -> list[int]:
    """The owner's photos that hold a face of every person, the newest shot first; a
    photo with no shot time comes last."""
    if not person_ids:
        return []
    where, params = person_where(person_ids)
    return [
        row["id"]
        for row in conn.execute(
            "SELECT p.id FROM photos p WHERE p.owner_id = ?" + where
            + " ORDER BY p.shot_at IS NULL, p.shot_at DESC, p.id DESC",
            (owner_id, *params),
        )
    ]
