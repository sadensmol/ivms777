"""Private share links to one memory or one album (design §3.2, §6).

A memory link follows the stored memory and goes with it; an album link is a snapshot of
the album's title, description and photos. A link is active while it exists and its
expiry, when set, is still ahead. A link may ask for a login and a password, and the
player (design §11.4) names a link by a signed JWT instead of its stored token.
"""

import json
import os
import re
import secrets
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import jwt

from accounts.passwords import DUMMY_HASH, hash_password, password_matches
from accounts.store import MIN_PASSWORD_LENGTH
from albums.base import Album
from config import Settings
from i18n import UserMessage
from ingest.people import people_in_photos

TOKEN_BYTES = 32
_STAMP = "%Y-%m-%dT%H:%M:%SZ"
_JWT_ALGORITHM = "HS256"
_SECRET_BYTES = 32
_LOGIN = re.compile(r"[A-Za-z0-9._-]{3,32}")


@dataclass(frozen=True, slots=True, kw_only=True)
class ShareLink:
    id: int
    owner_id: int
    token: str
    kind: str
    group_id: int | None
    title: str
    description: str
    show_names: bool
    created_at: str
    expires_at: str | None
    login: str | None = None
    has_password: bool = False

    @property
    def last_day(self) -> date | None:
        """The last date the link works on (UTC), or None when it never expires."""
        if self.expires_at is None:
            return None
        expires = datetime.strptime(self.expires_at, _STAMP).replace(tzinfo=UTC)
        return (expires - timedelta(days=1)).date()


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkOptions:
    expires_on: date | None
    show_names: bool
    login: str | None = None
    password: str | None = None


class ShareError(Exception):
    pass


class ShareTargetNotFound(ShareError):
    pass


class ShareExpiryInPast(ShareError):
    pass


class ShareRefused(UserMessage):
    """The login or the password of a new link is refused; the text says why."""


_SELECT = (
    "SELECT l.id, l.owner_id, l.token, l.kind, l.group_id, l.show_names, l.created_at, l.expires_at,"
    " l.login, l.password_hash IS NOT NULL AS has_password,"
    " CASE WHEN l.kind = 'memory' THEN g.name ELSE l.title END AS title,"
    " CASE WHEN l.kind = 'memory' THEN COALESCE(g.description, '') ELSE l.description END"
    " AS description"
    " FROM share_links l LEFT JOIN groups g ON g.id = l.group_id"
)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(_STAMP)


def _expires_at(expires_on: date | None, now: datetime) -> str | None:
    if expires_on is None:
        return None
    if expires_on < now.astimezone(UTC).date():
        raise ShareExpiryInPast(expires_on.isoformat())
    return _stamp(datetime.combine(expires_on + timedelta(days=1), time(), tzinfo=UTC))


def _to_link(row: sqlite3.Row) -> ShareLink:
    return ShareLink(
        id=int(row["id"]),
        owner_id=int(row["owner_id"]),
        token=row["token"],
        kind=row["kind"],
        group_id=row["group_id"],
        title=row["title"] or "",
        description=row["description"] or "",
        show_names=bool(row["show_names"]),
        created_at=row["created_at"],
        expires_at=row["expires_at"],
        login=row["login"],
        has_password=bool(row["has_password"]),
    )


def _check_credentials(options: LinkOptions) -> None:
    """Refuse a login without a password or the reverse, a login outside its form and a
    short password, before anything is written."""
    if options.login is not None and options.password is None:
        raise ShareRefused("A link with a login needs a password too.")
    if options.password is not None and options.login is None:
        raise ShareRefused("A link with a password needs a login too.")
    if options.login is not None and not _LOGIN.fullmatch(options.login):
        raise ShareRefused("A login is 3 to 32 letters, digits, dots, dashes or underscores.")
    if options.password is not None and len(options.password) < MIN_PASSWORD_LENGTH:
        raise ShareRefused(
            "The password needs at least {count} characters.", count=MIN_PASSWORD_LENGTH)


def _insert(
    conn: sqlite3.Connection, owner_id: int, kind: str, group_id: int | None, texts: tuple[str, str],
    options: LinkOptions, now: datetime,
) -> int:
    cursor = conn.execute(
        "INSERT INTO share_links(owner_id, token, kind, group_id, title, description,"
        " show_names, created_at, expires_at, login, password_hash)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (owner_id, secrets.token_urlsafe(TOKEN_BYTES), kind, group_id, *texts,
         int(options.show_names), _stamp(now), _expires_at(options.expires_on, now),
         options.login,
         hash_password(options.password) if options.password is not None else None),
    )
    return int(cursor.lastrowid)


def _by_id(conn: sqlite3.Connection, link_id: int) -> ShareLink:
    return _to_link(conn.execute(f"{_SELECT} WHERE l.id = ?", (link_id,)).fetchone())


def create_memory_link(
    conn: sqlite3.Connection, owner_id: int, group_id: int, options: LinkOptions, now: datetime
) -> ShareLink:
    """A link to the owner's memory `group_id`. Raises ShareTargetNotFound when it is not
    one, ShareExpiryInPast for an expiry before today (UTC), ShareRefused for a bad login
    or password."""
    _check_credentials(options)
    found = conn.execute(
        "SELECT 1 FROM groups WHERE id = ? AND owner_id = ? AND kind = 'memory'",
        (group_id, owner_id),
    ).fetchone()
    if found is None:
        raise ShareTargetNotFound(str(group_id))
    return _by_id(conn, _insert(conn, owner_id, "memory", group_id, ("", ""), options, now))


def create_album_link(
    conn: sqlite3.Connection, owner_id: int, album: Album, options: LinkOptions, now: datetime
) -> ShareLink:
    """A link to a snapshot of `album`: its title, description and photos as they are now.
    Raises ShareRefused for a bad login or password, before anything is written."""
    _check_credentials(options)
    conn.execute("BEGIN IMMEDIATE")
    try:
        link_id = _insert(conn, owner_id, "album", None, (album.title, album.description),
                          options, now)
        conn.execute(
            "INSERT INTO share_link_photos(link_id, photo_id, rank)"
            " SELECT ?, p.id, j.key FROM json_each(?) j JOIN photos p ON p.id = j.value"
            " WHERE p.owner_id = ?",
            (link_id, json.dumps(album.photo_ids), owner_id),
        )
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return _by_id(conn, link_id)


def active_link(conn: sqlite3.Connection, token: str, now: datetime) -> ShareLink | None:
    """The link of `token`, or None when it is unknown, revoked or expired."""
    row = conn.execute(
        f"{_SELECT} WHERE l.token = ? AND (l.expires_at IS NULL OR l.expires_at > ?)",
        (token, _stamp(now)),
    ).fetchone()
    return _to_link(row) if row is not None else None


def active_link_by_id(conn: sqlite3.Connection, link_id: int, now: datetime) -> ShareLink | None:
    """The link `link_id`, or None when it is unknown, revoked or expired."""
    row = conn.execute(
        f"{_SELECT} WHERE l.id = ? AND (l.expires_at IS NULL OR l.expires_at > ?)",
        (link_id, _stamp(now)),
    ).fetchone()
    return _to_link(row) if row is not None else None


def credentials_match(conn: sqlite3.Connection, link_id: int, login: str, password: str) -> bool:
    """Whether `login` and `password` open the link. A wrong login costs the same hash as a
    wrong password, so the time does not tell which one was wrong."""
    row = conn.execute("SELECT login, password_hash FROM share_links WHERE id = ?",
                       (link_id,)).fetchone()
    if row is None or row["password_hash"] is None or row["login"].casefold() != login.casefold():
        password_matches(password, DUMMY_HASH)
        return False
    return password_matches(password, row["password_hash"])


def share_secret(settings: Settings, *, create: bool) -> bytes | None:
    """The key that signs player links and unlock cookies (design §11.4):
    `IVMS777_SHARE_SECRET`, else the key file. With `create`, a missing key file is written
    (32 random bytes, mode 0600); without it a missing file is None — the player never
    writes."""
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


def link_jwt(link: ShareLink, secret: bytes) -> str:
    """The player's name for `link` (design §11.4): a JWT, HS256, `sub` = the link id and
    `exp` = its expiry when it has one."""
    claims: dict[str, object] = {"sub": str(link.id)}
    if link.expires_at is not None:
        claims["exp"] = int(datetime.strptime(link.expires_at, _STAMP)
                            .replace(tzinfo=UTC).timestamp())
    return jwt.encode(claims, secret, algorithm=_JWT_ALGORITHM)


def link_id_from_jwt(token: str, secret: bytes) -> int | None:
    """The link id a player token names, or None when its signature, algorithm or expiry is
    wrong."""
    try:
        claims = jwt.decode(token, secret, algorithms=[_JWT_ALGORITHM],
                            options={"require": ["sub"]})
    except jwt.InvalidTokenError:
        return None
    subject = claims["sub"]
    return int(subject) if isinstance(subject, str) and subject.isdigit() else None


def list_active_links(conn: sqlite3.Connection, owner_id: int, now: datetime) -> list[ShareLink]:
    """The owner's active links, newest first."""
    return [
        _to_link(row)
        for row in conn.execute(
            f"{_SELECT} WHERE l.owner_id = ? AND (l.expires_at IS NULL OR l.expires_at > ?)"
            " ORDER BY l.id DESC",
            (owner_id, _stamp(now)),
        )
    ]


def revoke_link(conn: sqlite3.Connection, owner_id: int, link_id: int) -> bool:
    """Delete the owner's link; False when there is none."""
    cursor = conn.execute(
        "DELETE FROM share_links WHERE id = ? AND owner_id = ?", (link_id, owner_id)
    )
    return cursor.rowcount > 0


def link_photo_ids(conn: sqlite3.Connection, link: ShareLink) -> list[int]:
    """The link's photos in order: a memory's photos now, or an album's snapshot less any
    photo deleted since."""
    if link.kind == "memory":
        query = (
            "SELECT gp.photo_id FROM group_photos gp JOIN photos p ON p.id = gp.photo_id"
            " WHERE gp.group_id = ? ORDER BY gp.rank"
        )
        target = link.group_id
    else:
        query = (
            "SELECT sp.photo_id FROM share_link_photos sp JOIN photos p ON p.id = sp.photo_id"
            " WHERE sp.link_id = ? ORDER BY sp.rank"
        )
        target = link.id
    return [int(row["photo_id"]) for row in conn.execute(query, (target,))]


def people_linked_to_photos(
    conn: sqlite3.Connection, owner_id: int, photo_ids: Iterable[int]
) -> bool:
    """Whether a face on any of these photos is attached to one of the owner's people."""
    return bool(people_in_photos(conn, owner_id, list(photo_ids)))


def people_linked_to_film(
    conn: sqlite3.Connection, owner_id: int, timeline: dict, decisions: dict | None
) -> bool:
    """Whether the film's build could have given a person's name to its story pass: a
    named face on one of its shots, a tribute's person, a saved voice telling the story or
    speaking, or a saved voice offered to the cast (a saved voice is a person's own voice).
    A film with no record of its build answers only by its shots."""
    shots = [shot.get("photo_id") for shot in timeline.get("shots") or []
             if isinstance(shot, dict)]
    if people_linked_to_photos(conn, owner_id, [pid for pid in shots if isinstance(pid, int)]):
        return True
    record = decisions or {}
    story = record.get("story") or {}
    if story.get("teller") or story.get("tribute") or (record.get("voice") or {}).get("saved"):
        return True
    offered = set((record.get("cast") or {}).get("offered") or [])
    if not offered:
        return False
    saved = {row["name"] for row in conn.execute(
        "SELECT name FROM saved_voices WHERE owner_id = ?", (owner_id,))}
    return bool(offered & saved)


def names_people(conn: sqlite3.Connection, owner_id: int, texts: Iterable[str]) -> bool:
    """Whether any text names one of the owner's people, case-blind and with "ё" read as
    "е" — the second layer, for text no person id is linked to. Fails closed: the exact
    name and each part of it ("Anna Smith" → "Anna", "Smith") always count, and so do their
    case and possessive forms ("Маша" → "Маши", "Машин", "Сашиной"; "Андрей" → "Андрея";
    "Павел" → "Павла"; "Лев" → "Льва"; "Пётр" → "Петра"; "Иван" → "Ивановой"; "Anna's").
    Other letters after a name make another word ("Ann" is not in "Annual")."""
    # A nickname is a name too: films and tributes call a person by it (§11.1).
    forms = [
        form
        for row in conn.execute("SELECT name, nickname FROM people WHERE owner_id = ?",
                                (owner_id,))
        for stored in (row["name"], row["nickname"]) if stored
        for name in _name_parts(_fold(stored))
        for form in _name_forms(name)
    ]
    if not forms:
        return False
    pattern = re.compile(rf"(?<!\w)(?:{'|'.join(forms)})(?!\w)", re.IGNORECASE)
    return any(pattern.search(_fold(text)) for text in texts)


# A name's last letter that its case forms replace. Each one is also an ending below, so a
# stem plus that letter is the exact name again.
_FINAL_VOWELS = "аяоеиыуюйьaeiouy"
# The endings a name takes in running text: Russian case endings, every letter a stem drops,
# and the English plural. Longest first, so one alternation wins.
_ENDINGS = tuple(sorted(
    {"ами", "ями", "ого", "его", "ому", "ему", "ой", "ей", "ою", "ею", "ом", "ем", "ам", "ям",
     "ах", "ях", "ов", "ев", "ий", "es", "s", *_FINAL_VOWELS},
    key=lambda ending: (-len(ending), ending),
))
_ENDING = f"(?:{'|'.join(_ENDINGS)})?(?:['’]s)?"
# A Russian possessive adjective made from a name ("Машин", "Сашиной", "Ивановой").
_POSSESSIVE = "(?:ин|ын|ов|ев)(?:ого|ому|ыми|ими|ой|ую|ым|ом|ых|ая|ое|ые|а|о|ы|у)?"
# The vowel that drops before a name's last consonant in its case forms ("Павел" → "Павла").
_FLEETING_VOWELS = "ео"
# What separates the parts of a stored name: spaces, hyphens and brackets.
_NAME_SEPARATORS = re.compile(r"[\s\-‐–—()\[\]{}]+")
_SHORTEST_PART = 2


def _fold(text: str) -> str:
    return text.replace("ё", "е").replace("Ё", "Е")


def _name_parts(name: str) -> list[str]:
    """The whole stored name and each part of it with at least two letters."""
    whole = name.strip()
    parts = [part for part in _NAME_SEPARATORS.split(whole)
             if sum(ch.isalpha() for ch in part) >= _SHORTEST_PART]
    return list(dict.fromkeys([whole, *parts])) if whole else parts


def _name_forms(name: str) -> list[str]:
    """The regex alternatives that match `name` in running text: the name itself, its stem
    without a final vowel, and its stem without a fleeting vowel ("Лев" → "Льв"), each with
    an optional case ending, and the name or stem as a possessive adjective."""
    bases = [name]
    if len(name) > 2 and name[-1].lower() in _FINAL_VOWELS:
        bases.append(name[:-1])
    forms = [f"{re.escape(base)}{ending}" for base in bases for ending in (_ENDING, _POSSESSIVE)]
    last = name[-1]
    if len(name) > 2 and name[-2].lower() in _FLEETING_VOWELS and last.isalpha() \
            and last.lower() not in _FINAL_VOWELS:
        forms.append(f"{re.escape(name[:-2])}ь?{re.escape(last)}{_ENDING}")
    return forms
