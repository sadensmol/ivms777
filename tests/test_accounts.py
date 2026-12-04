"""Accounts and sessions (design §3.2): `accounts/store.py`, `accounts/passwords.py`
and the `next` guard of the login gate."""

from datetime import UTC, datetime, timedelta

import pytest

from accounts.passwords import hash_password, password_matches
from accounts.store import (
    SignupRefused,
    account_for_session,
    authenticate,
    create_account,
    end_session,
    has_accounts,
    start_session,
)
from web.accounts_api import safe_next

LOGIN = "anna"
PASSWORD = "correct-horse"
OTHER_PASSWORD = "wrong-horse!"


def test_a_password_hash_matches_only_its_own_password():
    stored = hash_password(PASSWORD)

    assert password_matches(PASSWORD, stored)
    assert not password_matches(OTHER_PASSWORD, stored)


def test_two_hashes_of_one_password_differ_by_their_salt():
    assert hash_password(PASSWORD) != hash_password(PASSWORD)


def test_the_first_account_gets_the_owner_id_of_the_existing_library(conn):
    assert not has_accounts(conn)

    account = create_account(conn, LOGIN, PASSWORD)

    assert account.id == 1
    assert has_accounts(conn)


def test_a_login_taken_in_another_case_is_refused(conn):
    create_account(conn, LOGIN, PASSWORD)

    with pytest.raises(SignupRefused):
        create_account(conn, LOGIN.upper(), PASSWORD)


@pytest.mark.parametrize("login", ["ab", "a" * 33, "anna smith", "anna@home"])
def test_a_login_outside_the_rules_is_refused(conn, login):
    with pytest.raises(SignupRefused):
        create_account(conn, login, PASSWORD)
    assert not has_accounts(conn)


def test_a_password_of_seven_characters_is_refused(conn):
    with pytest.raises(SignupRefused):
        create_account(conn, LOGIN, "1234567")
    assert not has_accounts(conn)


def test_authenticate_accepts_only_the_right_pair(conn):
    created = create_account(conn, LOGIN, PASSWORD)

    assert authenticate(conn, LOGIN, PASSWORD) == created
    assert authenticate(conn, LOGIN, OTHER_PASSWORD) is None
    assert authenticate(conn, "nobody", PASSWORD) is None


def test_a_session_finds_its_account_until_it_ends(conn):
    account = create_account(conn, LOGIN, PASSWORD)
    token = start_session(conn, account.id)

    assert account_for_session(conn, token) == account

    end_session(conn, token)
    assert account_for_session(conn, token) is None


def test_the_database_keeps_no_session_token(conn):
    account = create_account(conn, LOGIN, PASSWORD)
    token = start_session(conn, account.id)

    stored = [row["token_hash"] for row in conn.execute("SELECT token_hash FROM account_sessions")]

    assert stored and token not in stored


def test_an_expired_session_opens_nothing(conn):
    account = create_account(conn, LOGIN, PASSWORD)
    token = start_session(conn, account.id)
    past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat(timespec="seconds")
    conn.execute("UPDATE account_sessions SET expires_at = ?", (past,))

    assert account_for_session(conn, token) is None
    assert conn.execute("SELECT COUNT(*) FROM account_sessions").fetchone()[0] == 0


@pytest.mark.parametrize(("target", "expected"), [
    ("/library?q=beach", "/library?q=beach"),
    ("", "/"),
    ("https://evil.example/x", "/"),
    ("//evil.example/x", "/"),
    ("/\\evil.example", "/"),
    ("library", "/"),
])
def test_next_is_only_ever_a_path_on_this_site(target, expected):
    assert safe_next(target) == expected
