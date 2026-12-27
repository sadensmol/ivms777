"""Accounts and sessions (design §3.2): `accounts/store.py`, `accounts/passwords.py`,
the `next` guard of the login gate, and the Cloudflare mailer and Turnstile check."""

import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from accounts.mail import CloudflareMailer, MailMessage, MailNotSent, build_mailer
from accounts.passwords import hash_password, password_matches
from accounts.store import (
    AccountRow,
    SignupRefused,
    account_for_session,
    authenticate,
    create_account,
    end_session,
    grant_tokens,
    has_accounts,
    list_accounts,
    spend_token,
    start_session,
    tokens_left,
)
from accounts.turnstile import CloudflareTurnstile, build_turnstile
from config import Settings
from db.connection import connect, migrate
from web.accounts_api import safe_next

LOGIN = "anna"
PASSWORD = "correct-horse"
OTHER_PASSWORD = "wrong-horse!"
OTHER_LOGIN = "boris"
FREE_TOKENS = 100
CF_ACCOUNT = "0123456789abcdef0123456789abcdef"
CF_TOKEN = "cf-email-token-never-shown"
MAIL_FROM = "ivms777 <login@photos.example.com>"
SEND_URL = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT}/email/sending/send"
SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
TURNSTILE_SITE_KEY = "0x4AAAAAAAtestsitekey"
TURNSTILE_SECRET = "turnstile-secret-never-shown"
CHECK_TOKEN = "turnstile-response-token"
REMOTE_IP = "203.0.113.7"
MESSAGE = MailMessage(to="anna@example.com", subject="Your ivms777 code: 482913",
                      text="Your code is 482913. It works for 10 minutes.")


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


def test_only_the_first_account_is_the_administrator(conn):
    first = create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)

    assert first.is_admin
    assert not later.is_admin
    assert authenticate(conn, LOGIN, PASSWORD).is_admin
    assert not account_for_session(conn, start_session(conn, later.id)).is_admin


def test_list_accounts_gives_every_account_with_its_token_counts(conn):
    first = create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)
    conn.execute("UPDATE accounts SET tokens_granted = 3, tokens_spent = 1 WHERE id = ?",
                 (later.id,))
    created = {row["id"]: row["created_at"]
               for row in conn.execute("SELECT id, created_at FROM accounts")}

    assert list_accounts(conn) == [
        AccountRow(id=first.id, login=LOGIN, created_at=created[first.id],
                   tokens_granted=0, tokens_spent=0),
        AccountRow(id=later.id, login=OTHER_LOGIN, created_at=created[later.id],
                   tokens_granted=3, tokens_spent=1),
    ]


def test_a_new_account_starts_with_the_free_allowance(conn):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)

    assert tokens_left(conn, later.id, FREE_TOKENS) == FREE_TOKENS
    assert tokens_left(conn, later.id, 7) == 7


def test_an_account_from_before_the_upgrade_has_the_full_allowance(conn):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)
    conn.execute("ALTER TABLE accounts DROP COLUMN tokens_granted")
    conn.execute("ALTER TABLE accounts DROP COLUMN tokens_spent")

    migrate(conn)

    assert tokens_left(conn, later.id, FREE_TOKENS) == FREE_TOKENS


def test_a_negative_free_allowance_setting_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("IVMS777_FREE_TOKENS", "-1")

    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path)


def test_a_grant_raises_tokens_left_by_exactly_the_amount(conn):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)

    assert grant_tokens(conn, later.id, 20)

    assert tokens_left(conn, later.id, FREE_TOKENS) == FREE_TOKENS + 20


def test_two_grants_add_up(conn):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)

    assert grant_tokens(conn, later.id, 20)
    assert grant_tokens(conn, later.id, 5)

    assert tokens_left(conn, later.id, FREE_TOKENS) == FREE_TOKENS + 25


def test_spending_takes_one_token_each_time_and_stops_at_zero(conn):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)

    spent = [spend_token(conn, later.id, 2) for _ in range(3)]

    assert spent == [True, True, False]
    assert tokens_left(conn, later.id, 2) == 0
    row = conn.execute("SELECT tokens_spent FROM accounts WHERE id = ?", (later.id,)).fetchone()
    assert row["tokens_spent"] == 2


def test_two_spends_racing_for_the_last_token_take_it_once(conn, settings):
    create_account(conn, LOGIN, PASSWORD)
    later = create_account(conn, OTHER_LOGIN, PASSWORD)
    connections = [connect(settings.db_path), connect(settings.db_path)]
    start = threading.Barrier(len(connections))
    results: list[bool] = []
    lock = threading.Lock()

    def spend(own: sqlite3.Connection) -> None:
        start.wait()
        taken = spend_token(own, later.id, 1)
        with lock:
            results.append(taken)

    threads = [threading.Thread(target=spend, args=(c,)) for c in connections]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
    finally:
        for c in connections:
            c.close()

    assert sorted(results) == [False, True]
    assert tokens_left(conn, later.id, 1) == 0
    row = conn.execute("SELECT tokens_spent FROM accounts WHERE id = ?", (later.id,)).fetchone()
    assert row["tokens_spent"] == 1


def _mailer(answer) -> CloudflareMailer:
    return CloudflareMailer(CF_ACCOUNT, SecretStr(CF_TOKEN), MAIL_FROM,
                            transport=httpx.MockTransport(answer))


def _send_error(mailer: CloudflareMailer) -> MailNotSent | None:
    try:
        mailer.send(MESSAGE)
    except MailNotSent as error:
        return error
    return None


def _refused(request: httpx.Request) -> httpx.Response:
    return httpx.Response(403, json={
        "success": False, "errors": [{"code": 10000, "message": "Authentication error"}]})


def _not_success(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "success": False, "errors": [{"code": 10001, "message": "email.sending.error"}]})


def _timed_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("timed out", request=request)


def _fields(request: httpx.Request) -> dict[str, str]:
    if request.headers.get("content-type", "").startswith("application/json"):
        return json.loads(request.content)
    return {key: values[0] for key, values in parse_qs(request.content.decode()).items()}


def test_the_cloudflare_mailer_posts_the_documented_send_request():
    seen: list[httpx.Request] = []

    def deliver(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"success": True,
                                         "result": {"delivered": [MESSAGE.to]}})

    error = _send_error(_mailer(deliver))

    assert error is None
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == SEND_URL
    assert request.headers.get("authorization") == f"Bearer {CF_TOKEN}"
    body = json.loads(request.content)
    assert {key: body.get(key) for key in ("to", "from", "subject", "text")} == {
        "to": MESSAGE.to, "from": MAIL_FROM, "subject": MESSAGE.subject, "text": MESSAGE.text}


@pytest.mark.parametrize("answer", [
    pytest.param(_refused, id="refused"),
    pytest.param(_not_success, id="success-false"),
    pytest.param(_timed_out, id="timeout"),
])
def test_a_failed_cloudflare_send_raises_mail_not_sent_without_the_token(answer, caplog):
    with caplog.at_level(logging.DEBUG):
        error = _send_error(_mailer(answer))

    assert isinstance(error, MailNotSent)
    assert CF_TOKEN not in str(error)
    assert CF_TOKEN not in caplog.text


def test_the_mailer_is_built_only_from_all_three_email_settings(tmp_path):
    full = Settings(data_dir=tmp_path, cloudflare_account_id=CF_ACCOUNT,
                    cloudflare_email_token=SecretStr(CF_TOKEN), mail_from=MAIL_FROM)
    without_token = Settings(data_dir=tmp_path, cloudflare_account_id=CF_ACCOUNT,
                             mail_from=MAIL_FROM)

    assert isinstance(build_mailer(full), CloudflareMailer)
    assert build_mailer(without_token) is None


def test_the_turnstile_check_passes_only_on_a_cloudflare_success():
    seen: list[httpx.Request] = []
    answers = iter([{"success": True}, {"success": False,
                                        "error-codes": ["invalid-input-response"]}])

    def verify(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=next(answers))

    check = CloudflareTurnstile(SecretStr(TURNSTILE_SECRET),
                                transport=httpx.MockTransport(verify))
    unreachable = CloudflareTurnstile(SecretStr(TURNSTILE_SECRET),
                                      transport=httpx.MockTransport(_timed_out))

    assert check.passes(CHECK_TOKEN, REMOTE_IP) is True
    assert check.passes(CHECK_TOKEN, REMOTE_IP) is False
    assert unreachable.passes(CHECK_TOKEN, REMOTE_IP) is False
    assert str(seen[0].url) == SITEVERIFY_URL
    sent = _fields(seen[0])
    assert (sent.get("secret"), sent.get("response"), sent.get("remoteip")) == (
        TURNSTILE_SECRET, CHECK_TOKEN, REMOTE_IP)


def test_the_turnstile_check_is_built_only_from_both_of_its_keys(tmp_path):
    both = Settings(data_dir=tmp_path, turnstile_site_key=TURNSTILE_SITE_KEY,
                    turnstile_secret=SecretStr(TURNSTILE_SECRET))
    site_key_only = Settings(data_dir=tmp_path, turnstile_site_key=TURNSTILE_SITE_KEY)

    assert isinstance(build_turnstile(both), CloudflareTurnstile)
    assert build_turnstile(site_key_only) is None


CODE_EMAIL = "anna@example.com"
CHALLENGE_LIFETIME = timedelta(minutes=30)
TRIES = 5


def _login_challenge(conn):
    # Imported here: the red base of the criterion tests above has no accounts.codes API.
    from accounts.codes import ChallengeParams, CodePurpose, start

    account = create_account(conn, LOGIN, PASSWORD)
    return start(conn, ChallengeParams(
        account_id=account.id, purpose=CodePurpose.LOGIN, email=CODE_EMAIL))


def test_a_resent_code_never_outlives_its_challenge(conn):
    from accounts import codes

    challenge = _login_challenge(conn)
    started = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=25)
    conn.execute("UPDATE account_codes SET created_at = ?", (started.isoformat(),))

    renewed = codes.renew(conn, challenge.token, CODE_EMAIL, "123456")

    pending = codes.find(conn, challenge.token)
    assert renewed
    assert pending is not None
    assert pending.expires_at <= started + CHALLENGE_LIFETIME


def test_a_challenge_whose_tries_are_used_up_accepts_no_code(conn):
    # sec-s5: racing wrong guesses left tries at the limit with the challenge still open.
    from accounts import codes
    from accounts.codes import CheckResult

    challenge = _login_challenge(conn)
    conn.execute("UPDATE account_codes SET tries = ?", (TRIES,))

    checked = codes.check(conn, challenge.token, challenge.code)

    assert checked.result is CheckResult.ENDED
