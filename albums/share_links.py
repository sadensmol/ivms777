"""Private share links to one memory or one album (design §3.2)."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime

from albums.base import Album


@dataclass(frozen=True, slots=True, kw_only=True)
class ShareLink:
    id: int
    token: str
    kind: str
    group_id: int | None
    title: str
    description: str
    show_names: bool
    created_at: str
    expires_at: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkOptions:
    expires_on: date | None
    show_names: bool


class ShareError(Exception):
    pass


class ShareTargetNotFound(ShareError):
    pass


class ShareExpiryInPast(ShareError):
    pass


_NO_LINK = ShareLink(id=0, token="", kind="", group_id=None, title="", description="",
                     show_names=False, created_at="", expires_at=None)


def create_memory_link(
    conn: sqlite3.Connection, owner_id: int, group_id: int, options: LinkOptions, now: datetime
) -> ShareLink:
    return _NO_LINK


def create_album_link(
    conn: sqlite3.Connection, owner_id: int, album: Album, options: LinkOptions, now: datetime
) -> ShareLink:
    return _NO_LINK


def active_link(conn: sqlite3.Connection, token: str, now: datetime) -> ShareLink | None:
    return None


def list_active_links(conn: sqlite3.Connection, owner_id: int, now: datetime) -> list[ShareLink]:
    return []


def revoke_link(conn: sqlite3.Connection, owner_id: int, link_id: int) -> bool:
    return False


def link_photo_ids(conn: sqlite3.Connection, link: ShareLink) -> list[int]:
    return []


def names_people(conn: sqlite3.Connection, owner_id: int, texts: Iterable[str]) -> bool:
    return False
