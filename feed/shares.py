"""Film share links (design §11.4): one row per link in `film_shares`, and the signed
token (PyJWT, HS256) that names it. The row decides whether a link still plays."""

import os
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from accounts.passwords import DUMMY_HASH, hash_password, password_matches
from accounts.store import MIN_PASSWORD_LENGTH
from config import Settings
from i18n import UserMessage

SHARE_DAYS = (1, 7, 30)
DEFAULT_SHARE_DAYS = 7
_ALGORITHM = "HS256"
_SECRET_BYTES = 32
_LOGIN = re.compile(r"[A-Za-z0-9._-]{3,32}")


class ShareRefused(UserMessage):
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


_COLUMNS = "id, owner_id, group_id, language, login, password_hash, created_at, expires_at"


def _share(row: sqlite3.Row) -> FilmShare:
    return FilmShare(
        id=row["id"], owner_id=int(row["owner_id"]), group_id=int(row["group_id"]),
        language=row["language"], login=row["login"],
        has_password=row["password_hash"] is not None,
        created_at=datetime.fromisoformat(row["created_at"]),
        expires_at=datetime.fromisoformat(row["expires_at"]),
    )


def _check(days: int, login: str | None, password: str | None) -> None:
    if days not in SHARE_DAYS:
        raise ShareRefused("A link lasts 1, 7 or 30 days.")
    if login is not None and password is None:
        raise ShareRefused("A link with a login needs a password too.")
    if password is not None and login is None:
        raise ShareRefused("A link with a password needs a login too.")
    if login is not None and not _LOGIN.fullmatch(login):
        raise ShareRefused("A login is 3 to 32 letters, digits, dots, dashes or underscores.")
    if password is not None and len(password) < MIN_PASSWORD_LENGTH:
        raise ShareRefused(
            "The password needs at least {count} characters.", count=MIN_PASSWORD_LENGTH)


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
    """Store a link to the film of `group_id` in `language`. Raises `ShareRefused` with
    the reason, and stores nothing, for a day count outside `SHARE_DAYS`, a login without
    a password or the reverse, a login outside its form or a short password."""
    _check(days, login, password)
    created = datetime.now(UTC)
    share = FilmShare(
        id=secrets.token_urlsafe(16), owner_id=owner_id, group_id=group_id,
        language=language, login=login, has_password=password is not None,
        created_at=created, expires_at=created + timedelta(days=days),
    )
    conn.execute(
        f"INSERT INTO film_shares({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (share.id, owner_id, group_id, language, login,
         hash_password(password) if password is not None else None,
         share.created_at.isoformat(), share.expires_at.isoformat()),
    )
    return share


def active_shares(
    conn: sqlite3.Connection, owner_id: int, group_id: int, language: str
) -> list[FilmShare]:
    """The unexpired links of one film, oldest first."""
    now = datetime.now(UTC)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM film_shares"
        " WHERE owner_id = ? AND group_id = ? AND language = ? ORDER BY created_at, id",
        (owner_id, group_id, language),
    ).fetchall()
    return [share for share in map(_share, rows) if share.expires_at > now]


def revoke_share(conn: sqlite3.Connection, owner_id: int, share_id: str) -> bool:
    cursor = conn.execute("DELETE FROM film_shares WHERE id = ? AND owner_id = ?",
                          (share_id, owner_id))
    return cursor.rowcount == 1


def active_share(conn: sqlite3.Connection, share_id: str, now: datetime) -> FilmShare | None:
    """The link `share_id` while it exists and has not expired at `now`, else None."""
    row = conn.execute(f"SELECT {_COLUMNS} FROM film_shares WHERE id = ?",
                       (share_id,)).fetchone()
    if row is None:
        return None
    share = _share(row)
    return share if share.expires_at > now else None


def credentials_match(
    conn: sqlite3.Connection, share_id: str, login: str, password: str
) -> bool:
    """Whether `login` and `password` open the link. An unknown login costs the same
    hash as a wrong password, so the time does not tell which one was wrong."""
    row = conn.execute("SELECT login, password_hash FROM film_shares WHERE id = ?",
                       (share_id,)).fetchone()
    if row is None or row["password_hash"] is None or row["login"].casefold() != login.casefold():
        password_matches(password, DUMMY_HASH)
        return False
    return password_matches(password, row["password_hash"])


def share_secret(settings: Settings, *, create: bool) -> bytes | None:
    """The key that signs links: `IVMS777_SHARE_SECRET`, else the key file. With
    `create`, a missing key file is written (32 random bytes, mode 0600); without it a
    missing file is None — the player never writes."""
    if settings.share_secret:
        return settings.share_secret.encode("utf-8")
    path = settings.share_secret_path
    if path.exists():
        return path.read_bytes()
    if not create:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}.{secrets.token_hex(8)}")
    descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(secrets.token_bytes(_SECRET_BYTES))
    try:
        # A link never replaces a key another process wrote first.
        os.link(draft, path)
    except FileExistsError:
        pass
    finally:
        draft.unlink()
    return path.read_bytes()


def share_token(share: FilmShare, secret: bytes) -> str:
    return jwt.encode({"sub": share.id, "exp": int(share.expires_at.timestamp())},
                      secret, algorithm=_ALGORITHM)


def share_id_from_token(token: str, secret: bytes) -> str | None:
    """The share id a token names, or None when its signature, algorithm or expiry is
    wrong."""
    try:
        claims = jwt.decode(token, secret, algorithms=[_ALGORITHM],
                            options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError:
        return None
    return str(claims["sub"])
