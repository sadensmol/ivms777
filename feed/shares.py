"""Film share links (design §11.4): one row per link in `film_shares`, and the signed
token (PyJWT, HS256) that names it. The row decides whether a link still plays."""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from config import Settings

SHARE_DAYS = (1, 7, 30)
DEFAULT_SHARE_DAYS = 7


class ShareRefused(Exception):
    """A share the owner asked for cannot be made; the message is the reason."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FilmShare:
    id: str
    owner_id: int
    group_id: int
    language: str
    login: str | None
    has_password: bool
    created_at: datetime
    expires_at: datetime


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def create_share(
    conn: sqlite3.Connection,
    owner_id: int,
    group_id: int,
    language: str,
    *,
    days: int,
    login: str | None,
    password: str | None,
) -> FilmShare:
    return FilmShare(id="", owner_id=0, group_id=0, language="", login=None,
                     has_password=False, created_at=_EPOCH, expires_at=_EPOCH)


def active_shares(
    conn: sqlite3.Connection, owner_id: int, group_id: int, language: str
) -> list[FilmShare]:
    return []


def revoke_share(conn: sqlite3.Connection, owner_id: int, share_id: str) -> bool:
    return False


def active_share(conn: sqlite3.Connection, share_id: str, now: datetime) -> FilmShare | None:
    return None


def credentials_match(
    conn: sqlite3.Connection, share_id: str, login: str, password: str
) -> bool:
    return False


def share_secret(settings: Settings, *, create: bool) -> bytes | None:
    return None


def share_token(share: FilmShare, secret: bytes) -> str:
    return ""


def share_id_from_token(token: str, secret: bytes) -> str | None:
    return None
