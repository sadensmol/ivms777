"""One-time email codes of the account flows (design §3.2): a login's second factor, a
new email's confirmation and a password restore.

A code belongs to a challenge: a random token in the browser's challenge cookie. The
database keeps only the token's SHA-256 and the code as an HMAC keyed by the token, so a
copy of the database checks no code.

A challenge lives at most CHALLENGE_MINUTES from its start, whatever is resent: after
that it is found by no lookup, so its tries and its sends cannot be stretched. Every send
of a challenge therefore falls within that time of its `created_at`, and the daily limit
counts the sends of every challenge of the account, or to the address, started within a
day and that time; an ended challenge stays that long for the count.
"""

import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum, StrEnum

from db.connection import immediate

CODE_DIGITS = 6
CODE_MINUTES = 10
MAX_TRIES = 5
RESEND_SECONDS = 60
MAX_SENDS_PER_DAY = 10
# Of those, the restores: a restore needs no password, so it may use up only a part of the
# day's code emails and never block the account's logins.
MAX_RESET_SENDS_PER_DAY = 3
CHALLENGE_MINUTES = 30
_LIFETIME = timedelta(minutes=CHALLENGE_MINUTES)
# A send in the last 24 hours belongs to a challenge started at most this long ago.
_COUNTED = timedelta(days=1) + _LIFETIME


class CodePurpose(StrEnum):
    LOGIN = "login"
    EMAIL = "email"
    RESET = "reset"


@dataclass(frozen=True, slots=True, kw_only=True)
class PendingCode:
    id: int
    account_id: int
    purpose: CodePurpose
    email: str  # where the code went, or the address a first send is reserved for
    has_code: bool  # False until the first code was sent (a login that needs an email)
    next_path: str | None
    tries: int
    sent_at: datetime
    expires_at: datetime

    def is_expired(self, now: datetime) -> bool:
        return self.expires_at <= now


@dataclass(frozen=True, slots=True, kw_only=True)
class Challenge:
    token: str
    code: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ChallengeParams:
    account_id: int
    purpose: CodePurpose
    email: str
    next_path: str | None = None


class SendRefused(Enum):
    """Why a challenge may not send a new code now."""

    ENDED = "the challenge ended"
    TOO_SOON = "asked again within a minute"
    TOO_MANY = "too many code emails today"


class CheckResult(Enum):
    ACCEPTED = "accepted"
    WRONG = "wrong"
    ENDED = "ended"


@dataclass(frozen=True, slots=True, kw_only=True)
class CodeCheck:
    result: CheckResult
    pending: PendingCode | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _code_hash(token: str, code: str) -> str:
    return hmac.new(token.encode("utf-8"), code.encode("utf-8"), hashlib.sha256).hexdigest()


def new_code() -> str:
    return f"{secrets.randbelow(10**CODE_DIGITS):0{CODE_DIGITS}d}"


def sends_today(conn: sqlite3.Connection, account_id: int | None, email: str = "",
                purpose: CodePurpose | None = None) -> int:
    """The code emails of the last 24 hours (of `purpose`, or of every purpose) that went
    to the account, or to `email` from any account. It errs on the safe side: a challenge
    started just over a day ago counts all its sends."""
    row = conn.execute(
        "SELECT COALESCE(SUM(sends), 0) FROM account_codes WHERE created_at > ?"
        " AND (account_id = ? OR (? <> '' AND lower(email) = lower(?)))"
        " AND (? IS NULL OR purpose = ?)",
        (_stamp(_now() - _COUNTED), account_id, email, email,
         purpose and purpose.value, purpose and purpose.value),
    ).fetchone()
    return int(row[0])


def may_send(conn: sqlite3.Connection, account_id: int | None, email: str,
             purpose: CodePurpose) -> bool:
    """Whether one more code email of `purpose` stays within the day's limits."""
    if sends_today(conn, account_id, email) >= MAX_SENDS_PER_DAY:
        return False
    return purpose is not CodePurpose.RESET or sends_today(
        conn, account_id, email, CodePurpose.RESET) < MAX_RESET_SENDS_PER_DAY


def start(conn: sqlite3.Connection, params: ChallengeParams) -> Challenge | None:
    """Open a challenge, with its first send counted, and end the account's open one of
    the same purpose; None when that send would pass the day's limits. The limits are
    checked and the send recorded in one write, so requests at the same time cannot
    both pass them; the caller sends the code after. With an empty email (a login of an
    account that has none yet) no code is made: the email comes first (`reserve`)."""
    now = _now()
    token = secrets.token_urlsafe(32)
    code = new_code() if params.email else ""
    with immediate(conn):
        conn.execute("DELETE FROM account_codes WHERE created_at <= ?",
                     (_stamp(now - _COUNTED),))
        if code and not may_send(conn, params.account_id, params.email, params.purpose):
            return None
        _open(conn, params, token, code, now)
    return Challenge(token=token, code=code)


def _open(conn: sqlite3.Connection, params: ChallengeParams, token: str, code: str,
          now: datetime) -> None:
    conn.execute(
        "UPDATE account_codes SET ended_at = ?"
        " WHERE account_id = ? AND purpose = ? AND ended_at IS NULL",
        (_stamp(now), params.account_id, params.purpose.value),
    )
    conn.execute(
        "INSERT INTO account_codes(account_id, purpose, email, code_hash, challenge_hash,"
        " sends, next_path, created_at, sent_at, expires_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (params.account_id, params.purpose.value, params.email,
         _code_hash(token, code) if code else "", _token_hash(token), 1 if code else 0,
         params.next_path, _stamp(now), _stamp(now),
         _stamp(now + timedelta(minutes=CODE_MINUTES))),
    )


def find(conn: sqlite3.Connection, token: str) -> PendingCode | None:
    """The open challenge of the token, or None (unknown, used, ended or older than
    CHALLENGE_MINUTES)."""
    if not token:
        return None
    row = conn.execute(
        "SELECT id, account_id, purpose, email, code_hash <> '' AS has_code, next_path,"
        " tries, sent_at, expires_at FROM account_codes"
        " WHERE challenge_hash = ? AND ended_at IS NULL AND created_at > ?",
        (_token_hash(token), _stamp(_now() - _LIFETIME)),
    ).fetchone()
    if row is None:
        return None
    return PendingCode(
        id=row["id"], account_id=row["account_id"], purpose=CodePurpose(row["purpose"]),
        email=row["email"], has_code=bool(row["has_code"]), next_path=row["next_path"],
        tries=row["tries"],
        sent_at=datetime.fromisoformat(row["sent_at"]),
        expires_at=datetime.fromisoformat(row["expires_at"]),
    )


def reserve(conn: sqlite3.Connection, token: str, email: str) -> SendRefused | None:
    """Claim the challenge's next code email to `email` before it is sent: within the
    60-second wait (after the first send) and the day's limits, the send is counted, and
    its time and its address recorded, in one write; so of requests at the same moment
    only one passes, and the address's own daily limit counts the send at once. None
    when the send may go; the reason otherwise."""
    now = _now()
    with immediate(conn):
        row = conn.execute(
            "SELECT id, account_id, purpose, sends, sent_at FROM account_codes"
            " WHERE challenge_hash = ? AND ended_at IS NULL AND created_at > ?",
            (_token_hash(token), _stamp(now - _LIFETIME)),
        ).fetchone()
        if row is None:
            return SendRefused.ENDED
        waited = now - datetime.fromisoformat(row["sent_at"])
        if row["sends"] and waited < timedelta(seconds=RESEND_SECONDS):
            return SendRefused.TOO_SOON
        if not may_send(conn, row["account_id"], email, CodePurpose(row["purpose"])):
            return SendRefused.TOO_MANY
        conn.execute(
            "UPDATE account_codes SET sends = sends + 1, sent_at = ?, email = ? WHERE id = ?",
            (_stamp(now), email, row["id"]))
    return None


def renew(conn: sqlite3.Connection, token: str, email: str, code: str) -> bool:
    """`code`, sent to `email` after `reserve`, replaces the challenge's code: the old one
    stops working and the time limit and the tries start again. The code never outlives
    the challenge. False when the challenge is no longer open."""
    now = _now()
    row = conn.execute(
        "SELECT created_at FROM account_codes"
        " WHERE challenge_hash = ? AND ended_at IS NULL AND created_at > ?",
        (_token_hash(token), _stamp(now - _LIFETIME)),
    ).fetchone()
    if row is None:
        return False
    expires = min(now + timedelta(minutes=CODE_MINUTES),
                  datetime.fromisoformat(row["created_at"]) + _LIFETIME)
    cursor = conn.execute(
        "UPDATE account_codes SET email = ?, code_hash = ?, tries = 0, expires_at = ?"
        " WHERE challenge_hash = ? AND ended_at IS NULL AND created_at = ?",
        (email, _code_hash(token, code), _stamp(expires), _token_hash(token),
         row["created_at"]),
    )
    return cursor.rowcount == 1


def discard(conn: sqlite3.Connection, token: str) -> None:
    """Drop a challenge whose first email was never sent, so it counts for nothing."""
    conn.execute("DELETE FROM account_codes WHERE challenge_hash = ?", (_token_hash(token),))


def check(conn: sqlite3.Connection, token: str, code: str) -> CodeCheck:
    """Check `code` against the challenge. Every check first takes one of its 5 tries in
    one statement, so checks sent at the same time never get more; with none left the
    challenge ends. An expired code is wrong, like any other."""
    pending = find(conn, token)
    if pending is None:
        return CodeCheck(result=CheckResult.ENDED)
    row = conn.execute(
        "UPDATE account_codes SET tries = tries + 1"
        " WHERE id = ? AND ended_at IS NULL AND tries < ? RETURNING tries, code_hash",
        (pending.id, MAX_TRIES),
    ).fetchone()
    if row is None:
        end(conn, pending.id)
        return CodeCheck(result=CheckResult.ENDED)
    given = code.strip()
    right = bool(row["code_hash"]) and hmac.compare_digest(
        row["code_hash"], _code_hash(token, given))
    if right and not pending.is_expired(_now()):
        # Ending the row and accepting the code are one step, so a code opens one session.
        if not end(conn, pending.id):
            return CodeCheck(result=CheckResult.ENDED)
        return CodeCheck(result=CheckResult.ACCEPTED, pending=pending)
    if row["tries"] >= MAX_TRIES:
        end(conn, pending.id)
        return CodeCheck(result=CheckResult.ENDED)
    return CodeCheck(result=CheckResult.WRONG, pending=pending)


def end_all(conn: sqlite3.Connection, account_id: int) -> None:
    """End every open challenge of the account: a code asked for under its old password
    or email opens nothing after a change."""
    conn.execute(
        "UPDATE account_codes SET ended_at = ? WHERE account_id = ? AND ended_at IS NULL",
        (_stamp(_now()), account_id))


def end(conn: sqlite3.Connection, pending_id: int) -> bool:
    """End the challenge; False when it had already ended."""
    cursor = conn.execute(
        "UPDATE account_codes SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
        (_stamp(_now()), pending_id))
    return cursor.rowcount == 1
