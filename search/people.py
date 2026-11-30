"""The person filter (design §9, §13): a photo of a person holds a face whose face group is
attached to that person. One home for the filter clause, the sidebar counts and the match
of the owner's people names in a typed text, used by the library and chat alike."""

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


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
    return NamedPeople(person_ids=(), names=(), rest="")


def only_filler(text: str) -> bool:
    return False


def person_filter(
    conn: sqlite3.Connection, owner_id: int, params: Mapping[str, str]
) -> list[int]:
    return []


def person_where(person_ids: Sequence[int]) -> tuple[str, list[object]]:
    return "", []


def person_photo_counts(conn: sqlite3.Connection, owner_id: int) -> list[PersonPhotos]:
    return []


def photos_of_people(
    conn: sqlite3.Connection, owner_id: int, person_ids: Sequence[int]
) -> list[int]:
    return []
