"""Accounts and their sessions (design §3.2).

An account's id is the `owner_id` of every row it owns. The first account gets id 1,
the owner of the library that existed before accounts, so that library becomes its
library and nothing moves.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from accounts import codes
from accounts.passwords import DUMMY_HASH, hash_password, password_matches
from i18n import UserMessage

MIN_PASSWORD_LENGTH = 8
SESSION_DAYS = 30
FIRST_ACCOUNT_ID = 1
MAX_GRANT = 10_000
MAX_EMAIL_LENGTH = 254
_LOGIN = re.compile(r"[A-Za-z0-9._-]{3,32}")
_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(\.[^@\s.]+)+")


@dataclass(frozen=True, slots=True, kw_only=True)
class Account:
    id: int
    login: str
    email: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.id == FIRST_ACCOUNT_ID


@dataclass(frozen=True, slots=True, kw_only=True)
class AccountRow:
    id: int
    login: str
    created_at: str
    tokens_granted: int
    tokens_spent: int
    email: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.id == FIRST_ACCOUNT_ID

    def tokens_left(self, free_tokens: int) -> int:
        return max(0, free_tokens + self.tokens_granted - self.tokens_spent)


class SignupRefused(UserMessage):
    """The login, the email or the password cannot be used; the text says why."""


def parse_email(typed: str) -> str:
    """The address as it is kept: trimmed, at most 254 characters, one `@`, no space,
    and a dot in the domain."""
    email = typed.strip()
    if len(email) > MAX_EMAIL_LENGTH or not _EMAIL.fullmatch(email):
        raise SignupRefused("Enter a valid email address.")
    return email


def check_new_password(password: str, repeat: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise SignupRefused(
            "The password needs at least {count} characters.", count=MIN_PASSWORD_LENGTH)
    if not hmac.compare_digest(password.encode("utf-8"), repeat.encode("utf-8")):
        raise SignupRefused("The two passwords differ.")


def email_taken(conn: sqlite3.Connection, email: str, *, other_than: int | None = None) -> bool:
    row = conn.execute("SELECT id FROM accounts WHERE email = ?", (email,)).fetchone()
    return row is not None and row["id"] != other_than


def _now() -> datetime:
    return datetime.now(UTC)


def has_accounts(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM accounts LIMIT 1").fetchone() is not None


def create_account(conn: sqlite3.Connection, login: str, password: str) -> Account:
    if not _LOGIN.fullmatch(login):
        raise SignupRefused(
            "A login is 3 to 32 letters, digits, dots, dashes or underscores.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise SignupRefused(
            "The password needs at least {count} characters.", count=MIN_PASSWORD_LENGTH)
    try:
        cursor = conn.execute(
            "INSERT INTO accounts(login, password_hash, created_at) VALUES (?, ?, ?)",
            (login, hash_password(password), _now().isoformat(timespec="seconds")),
        )
    except sqlite3.IntegrityError as error:
        raise SignupRefused("This login is taken. Choose another one.") from error
    return Account(id=int(cursor.lastrowid), login=login)


def _account(row: sqlite3.Row) -> Account:
    return Account(id=row["id"], login=row["login"], email=row["email"])


def account_by_name(conn: sqlite3.Connection, name: str) -> Account | None:
    """The account whose login or confirmed email is `name`, case-blind. A login holds
    no `@` and an email always does, so at most one account matches."""
    row = conn.execute(
        "SELECT id, login, email FROM accounts WHERE login = ? OR email = ?", (name, name),
    ).fetchone()
    return _account(row) if row else None


def account_by_id(conn: sqlite3.Connection, account_id: int) -> Account | None:
    row = conn.execute("SELECT id, login, email FROM accounts WHERE id = ?",
                       (account_id,)).fetchone()
    return _account(row) if row else None


def authenticate(conn: sqlite3.Connection, login: str, password: str) -> Account | None:
    """The account of `login` (its login or its confirmed email) when `password` is its
    password."""
    row = conn.execute(
        "SELECT id, login, email, password_hash FROM accounts WHERE login = ? OR email = ?",
        (login, login),
    ).fetchone()
    if row is None:
        password_matches(password, DUMMY_HASH)
        return None
    if not password_matches(password, row["password_hash"]):
        return None
    return _account(row)


def password_is(conn: sqlite3.Connection, account_id: int, password: str) -> bool:
    row = conn.execute("SELECT password_hash FROM accounts WHERE id = ?",
                       (account_id,)).fetchone()
    if row is None:
        password_matches(password, DUMMY_HASH)
        return False
    return password_matches(password, row["password_hash"])


@contextmanager
def _write(conn: sqlite3.Connection) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def set_password(conn: sqlite3.Connection, account_id: int, password: str) -> None:
    """Set the password; every open code challenge of the account ends with it."""
    password_hash = hash_password(password)
    with _write(conn):
        codes.end_all(conn, account_id)
        conn.execute("UPDATE accounts SET password_hash = ? WHERE id = ?",
                     (password_hash, account_id))


def set_email(conn: sqlite3.Connection, account_id: int, email: str) -> bool:
    """Make `email` the account's confirmed email, and end every open code challenge of
    the account; False (and nothing changed) when another account has the email."""
    try:
        with _write(conn):
            codes.end_all(conn, account_id)
            conn.execute("UPDATE accounts SET email = ? WHERE id = ?", (email, account_id))
    except sqlite3.IntegrityError:
        return False
    return True


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def start_session(conn: sqlite3.Connection, account_id: int) -> str:
    """Open a session and return its token, the cookie value. Only its hash is stored."""
    token = secrets.token_urlsafe(32)
    now = _now()
    conn.execute(
        "INSERT INTO account_sessions(token_hash, account_id, created_at, expires_at)"
        " VALUES (?, ?, ?, ?)",
        (_token_hash(token), account_id, now.isoformat(timespec="seconds"),
         (now + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")),
    )
    return token


def account_for_session(conn: sqlite3.Connection, token: str) -> Account | None:
    row = conn.execute(
        "SELECT a.id, a.login, a.email, s.expires_at FROM account_sessions s"
        " JOIN accounts a ON a.id = s.account_id WHERE s.token_hash = ?",
        (_token_hash(token),),
    ).fetchone()
    if row is None:
        return None
    if datetime.fromisoformat(row["expires_at"]) <= _now():
        end_session(conn, token)
        return None
    return _account(row)


def csrf_token(session_token: str) -> str:
    """The session's same-origin marker (design §3.2): only a page of this app, which
    the server gave it, can send it; it does not reveal the session token."""
    return hmac.new(session_token.encode("ascii"), b"ivms777 csrf", hashlib.sha256).hexdigest()


def end_session(conn: sqlite3.Connection, token: str) -> None:
    conn.execute("DELETE FROM account_sessions WHERE token_hash = ?", (_token_hash(token),))


def end_sessions(conn: sqlite3.Connection, account_id: int, *, keep: str | None = None) -> None:
    """End every session of the account; `keep` names the one session that stays."""
    conn.execute(
        "DELETE FROM account_sessions WHERE account_id = ? AND token_hash != ?",
        (account_id, _token_hash(keep) if keep else ""),
    )


def list_accounts(conn: sqlite3.Connection) -> list[AccountRow]:
    rows = conn.execute(
        "SELECT id, login, created_at, tokens_granted, tokens_spent FROM accounts ORDER BY id"
    ).fetchall()
    return [AccountRow(id=row["id"], login=row["login"], created_at=row["created_at"],
                       tokens_granted=row["tokens_granted"], tokens_spent=row["tokens_spent"])
            for row in rows]


def tokens_left(conn: sqlite3.Connection, account_id: int, free_tokens: int) -> int:
    row = conn.execute(
        "SELECT tokens_granted, tokens_spent FROM accounts WHERE id = ?", (account_id,)
    ).fetchone()
    if row is None:
        return 0
    return max(0, free_tokens + row["tokens_granted"] - row["tokens_spent"])


def spend_token(conn: sqlite3.Connection, account_id: int, free_tokens: int) -> bool:
    """Take one token when one is left. One statement, so two callers racing for the
    last token never both get it."""
    cursor = conn.execute(
        "UPDATE accounts SET tokens_spent = tokens_spent + 1"
        " WHERE id = ? AND ? + tokens_granted - tokens_spent > 0",
        (account_id, free_tokens),
    )
    return cursor.rowcount == 1


def grant_tokens(conn: sqlite3.Connection, account_id: int, amount: int) -> bool:
    cursor = conn.execute(
        "UPDATE accounts SET tokens_granted = tokens_granted + ? WHERE id = ?",
        (amount, account_id),
    )
    return cursor.rowcount == 1
