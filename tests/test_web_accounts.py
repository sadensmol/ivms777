"""Accounts through the HTTP routes (design §3.2): the login gate and its switch, create
account, log in, log out, sessions across a restart, the first account's library,
isolation between accounts, shared files on a folder delete, long jobs per account, and the
email second factor, password restore, Account page and Cloudflare checks."""

import hashlib
import hmac
import json
import logging
import re
import threading
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from accounts.mail import CloudflareMailer, MailMessage, MailNotSent
from accounts.passwords import hash_password, password_matches
from accounts.store import start_session
from albums.memory_store import Memory, group_id_for_album_key, replace_memories
from config import Settings
from db.settings import set_setting
from feed.ideas import MAX_IDEA_CHARS, read_idea
from inference.fakes import FakeInferenceClient
from ingest.pipeline import drain_pass
from ingest.receive import receive
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab
from ingest.worker import drain, thumbnail_handler
from storage.keys import content_key
from tests.factories import add_face, add_face_group, add_person, add_photo, add_upload
from tests.fixtures import jpeg_bytes_with_exif, sha
from tests.pages import Page, forms, has_cyrillic, store_language, visible_text
from web.accounts_api import CHALLENGE_COOKIE, EMAIL_NOT_SET_UP, NO_TOKENS
from web.app import VOCAB_PATH, create_app

LOGIN_A = "alice"
LOGIN_B = "bobby"
PASSWORD = "pass8chr"
OTHER_PASSWORD = "another-pass"
SHORT_PASSWORD = "seven77"
PERSON_NAME = "Grandma Rose"
REDIRECTS = (302, 303, 307)
GRID_PX = 320
DETAIL_PX = 1600
WAIT_S = 10
SESSION_COOKIE = "ivms777_session"
ADMIN_ID = 1
USER_ID = 2
MEMORY = "memory-0"
UNKNOWN_MEMORY = "memory-99"
QUESTION = "hello there"
DIRECT_QUESTION = "how many memories do I have"
ANSWER = "Hello from the fake model."
ROUTE_NONE = json.dumps({"tool": "none", "query": None})
SHELL_PAGES = ("/upload", "/library", "/chat", "/organize", "/people", "/voices")


def _login_settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )


@pytest.fixture
def login_settings(tmp_path) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _login_settings(tmp_path)


@pytest.fixture
def app(login_settings):
    return create_app(login_settings)


def _client(app, cookies=None) -> TestClient:
    return TestClient(app, follow_redirects=False, cookies=cookies)


def _is_login_redirect(response) -> bool:
    if response.status_code not in REDIRECTS:
        return False
    return urlsplit(response.headers.get("location", "")).path == "/login"


def _asks_for_a_password(body: str) -> bool:
    return bool(Page(body).find_all("input", name="password"))


def _shows_photo(body: str, photo_id: int) -> bool:
    return any(
        value.startswith(f"/thumb/{photo_id}")
        for element in Page(body).elements
        for name, value in element.attrs.items() if name in {"src", "href"}
    )


def _local_target(location: str) -> str:
    parts = urlsplit(location)
    assert parts.netloc in ("", "testserver"), location
    return f"{parts.path}?{parts.query}" if parts.query else parts.path


def _receive_photo(app, root_label: str = "Pictures") -> tuple[int, bytes]:
    """One real photo of owner 1 (the library already on the device), thumbnails made."""
    ctx = app.state.context
    upload_id = add_upload(ctx.conn, root_label=root_label)
    data = jpeg_bytes_with_exif(model="X-T5")
    result = receive(
        ctx.conn, ctx.originals, owner_id=1, upload_id=upload_id,
        rel_path=f"{root_label}/beach.jpg", declared_hash=sha(data), data=data,
    )
    drain(ctx.conn, {"thumbnail": thumbnail_handler(ctx.originals, ctx.derived, GRID_PX, DETAIL_PX)})
    return result.photo_id, data


@pytest.fixture
def seeded(app):
    """A device with a library from before accounts: a photo, a person and a face group."""
    conn = app.state.context.conn
    photo_id, _ = _receive_photo(app)
    person_id = add_person(conn, name=PERSON_NAME)
    group_id = add_face_group(conn, person_id=person_id)
    add_face(conn, photo_id=photo_id, group_id=group_id, vector=[1.0, 0.0, 0.0, 0.0])
    return {"photo": photo_id, "person": person_id, "group": group_id}




def test_a_page_without_a_session_goes_to_login_and_returns_to_the_same_query(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    visitor = _client(app)

    asked = visitor.get("/library?q=beach")

    assert _is_login_redirect(asked)
    next_target = parse_qs(urlsplit(asked.headers["location"]).query)["next"][0]
    assert next_target == "/library?q=beach"
    login_page = visitor.get(asked.headers["location"])
    assert login_page.status_code == 200
    assert _asks_for_a_password(login_page.text)
    assert _location_path(_post_login(visitor, LOGIN_A, next_target=next_target)) == "/login/code"
    back = _enter_code(visitor, _code(mailbox, EMAIL_A))
    assert back.status_code in REDIRECTS
    assert _local_target(back.headers["location"]) == "/library?q=beach"


@pytest.mark.parametrize(
    "target",
    [
        pytest.param("https://evil.example/steal", id="absolute"),
        pytest.param("//evil.example/steal", id="protocol-relative"),
    ],
)
def test_login_never_returns_to_another_site(app, mailbox, target):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    assert _location_path(_post_login(person, LOGIN_A, next_target=target)) == "/login/code"

    back = _enter_code(person, _code(mailbox, EMAIL_A))

    assert back.status_code in REDIRECTS
    parts = urlsplit(back.headers["location"])
    assert parts.netloc in ("", "testserver")
    assert parts.path.startswith("/")
    assert not parts.path.startswith("//")


def test_an_htmx_call_without_a_session_is_a_401_that_points_at_login(app):
    response = _client(app).get("/upload/progress", headers={"HX-Request": "true"})

    assert response.status_code == 401
    assert urlsplit(response.headers.get("HX-Redirect", "")).path == "/login"


def test_an_api_call_without_a_session_is_a_401_and_changes_nothing(app):
    response = _client(app).post("/api/upload/start", json={"root_label": "Intruder"})

    assert response.status_code == 401
    conn = app.state.context.conn
    assert conn.execute("SELECT 1 FROM uploads WHERE root_label = 'Intruder'").fetchone() is None


def test_require_login_false_from_the_environment_keeps_the_single_owner_app(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IVMS777_REQUIRE_LOGIN", "false")
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000",
    )

    assert settings.require_login is False
    client = _client(create_app(settings))
    assert client.get("/library").status_code == 200
    started = client.post("/api/upload/start", json={"root_label": "Solo"})
    assert started.status_code == 200
    row = client.app.state.context.conn.execute(
        "SELECT owner_id FROM uploads WHERE id = ?", (started.json()["upload_id"],)
    ).fetchone()
    assert row["owner_id"] == settings.owner_id


def test_login_is_required_when_the_setting_is_not_given(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000",
    )

    response = _client(create_app(settings)).get("/upload")

    assert _is_login_redirect(response)




def test_create_account_with_an_eight_character_password_logs_the_person_in(app, mailbox):
    person = _client(app)

    assert _location_path(_post_signup(person, LOGIN_A, EMAIL_A)) == "/login/code"
    created = _enter_code(person, _code(mailbox, EMAIL_A))

    assert created.status_code in REDIRECTS
    library = person.get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)


def test_create_account_refuses_a_login_taken_in_another_case(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    second = _client(app)

    refused = second.post("/signup", data={
        "login": LOGIN_A.upper(), "email": EMAIL_B, "password": OTHER_PASSWORD,
        "password_repeat": OTHER_PASSWORD})

    assert refused.status_code not in REDIRECTS
    assert _asks_for_a_password(refused.text)
    assert _is_login_redirect(second.get("/library"))
    assert mailbox.sent == []
    assert _post_login(_client(app), LOGIN_A.upper(), OTHER_PASSWORD).status_code == 401
    assert _location_path(_post_login(_client(app), LOGIN_A)) == "/login/code"


def test_create_account_refuses_a_password_shorter_than_eight_characters(app, mailbox):
    person = _client(app)

    refused = person.post("/signup", data={
        "login": LOGIN_A, "email": EMAIL_A, "password": SHORT_PASSWORD,
        "password_repeat": SHORT_PASSWORD})

    assert refused.status_code not in REDIRECTS
    assert _asks_for_a_password(refused.text)
    assert _is_login_redirect(person.get("/library"))
    assert _account_count(app) == 0
    assert mailbox.sent == []




def test_log_in_with_the_right_pair_opens_the_app(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    logged_in = _enter_code(person, _start_login(mailbox, person))

    assert logged_in.status_code in REDIRECTS
    library = person.get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)


def test_a_wrong_password_and_an_unknown_login_get_the_same_refusal(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    wrong_client, unknown_client = _client(app), _client(app)
    unknown_login = "nobody"

    wrong = _post_login(wrong_client, LOGIN_A, OTHER_PASSWORD)
    unknown = _post_login(unknown_client, unknown_login, OTHER_PASSWORD)

    assert wrong.status_code not in REDIRECTS
    assert _asks_for_a_password(wrong.text)
    assert wrong.status_code == unknown.status_code
    assert wrong.text.replace(LOGIN_A, "") == unknown.text.replace(unknown_login, "")
    assert _is_login_redirect(wrong_client.get("/library"))
    assert _is_login_redirect(unknown_client.get("/library"))
    assert mailbox.sent == []




def test_log_out_sends_the_next_page_request_to_login(app):
    person = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    assert person.get("/library").status_code == 200

    person.post("/logout")

    assert _is_login_redirect(person.get("/library"))


def test_a_cookie_kept_from_before_log_out_opens_nothing(app):
    person = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    kept = dict(person.cookies)

    person.post("/logout")

    assert _is_login_redirect(_client(app, cookies=kept).get("/library"))




def test_a_session_survives_an_app_restart(login_settings):
    first_run = create_app(login_settings)
    person = _session_client(first_run, _add_account(first_run, LOGIN_A, EMAIL_A))
    kept = dict(person.cookies)

    restarted = create_app(login_settings)

    library = _client(restarted, cookies=kept).get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)
    assert _is_login_redirect(_client(restarted).get("/library"))




def test_the_first_account_owns_the_library_already_on_the_device(app, seeded):
    first = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    second = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    assert _shows_photo(first.get("/library").text, seeded["photo"])
    assert first.get(f"/thumb/{seeded['photo']}").status_code == 200
    assert PERSON_NAME in visible_text(first.get("/people").text)
    assert not _shows_photo(second.get("/library").text, seeded["photo"])




def test_another_account_lists_none_of_the_first_accounts_photos_or_people(app, seeded):
    _add_account(app, LOGIN_A, EMAIL_A)
    other = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    library = other.get("/library")
    people = other.get("/people")

    assert library.status_code == 200
    assert not _shows_photo(library.text, seeded["photo"])
    assert people.status_code == 200
    assert PERSON_NAME not in people.text


@pytest.mark.parametrize(
    "link",
    [
        pytest.param("/photo/{photo}", id="photo"),
        pytest.param("/thumb/{photo}", id="thumb"),
        pytest.param("/thumb/{photo}?size=detail", id="detail-image"),
        pytest.param("/people/{person}", id="person"),
        pytest.param("/faces/{group}", id="face-group"),
    ],
)
def test_a_direct_link_to_another_accounts_item_is_404(app, seeded, link):
    _add_account(app, LOGIN_A, EMAIL_A)
    other = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    response = other.get(link.format(**seeded))

    assert response.status_code == 404




def _upload_as(client: TestClient, root_label: str, data: bytes):
    started = client.post("/api/upload/start", json={"root_label": root_label})
    assert started.status_code == 200
    upload_id = started.json()["upload_id"]
    sent = client.post(
        "/api/upload/file",
        data={"upload_id": upload_id, "rel_path": f"{root_label}/beach.jpg",
              "content_hash": sha(data)},
        files={"file": ("beach.jpg", data, "image/jpeg")},
    )
    assert sent.status_code == 200
    assert client.post("/api/upload/finish", json={"upload_id": upload_id}).status_code == 200
    return sent.json()


def test_a_photo_the_first_account_has_becomes_a_photo_of_its_own_for_another(app):
    a_photo, data = _receive_photo(app)
    _add_account(app, LOGIN_A, EMAIL_A)
    other = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    sent = _upload_as(other, "Shared", data)

    assert sent["status"] == "stored"
    assert sent["photo_id"] != a_photo
    assert _shows_photo(other.get("/library").text, sent["photo_id"])


def test_another_accounts_folder_delete_keeps_the_first_accounts_photo_and_files(app):
    ctx = app.state.context
    a_photo, data = _receive_photo(app)
    first = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    other = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    b_photo = _upload_as(other, "Shared", data)["photo_id"]
    assert b_photo != a_photo

    deleted = other.post("/upload/folder/delete", data={"root_label": "Shared"})
    assert deleted.status_code in REDIRECTS
    drain_pass(ctx, load_vocab(VOCAB_PATH))

    conn = ctx.conn
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (b_photo,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM photos WHERE id = ?", (a_photo,)).fetchone() is not None
    digest = sha(data)
    assert ctx.originals.exists(content_key(digest, ".jpg"))
    assert ctx.derived.exists(thumb_key(digest, GRID_PX))
    assert ctx.derived.exists(thumb_key(digest, DETAIL_PX))
    assert first.get(f"/thumb/{a_photo}").status_code == 200
    assert first.get(f"/thumb/{a_photo}?size=detail").status_code == 200




class _HeldInference(FakeInferenceClient):
    """A fake planner that holds its first call until the test releases it, so the
    memories build is still running while another account looks at the progress."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses)
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(self, *args, **kwargs) -> str:
        self.entered.set()
        self.release.wait(timeout=WAIT_S)
        return super().complete(*args, **kwargs)


def test_another_account_never_sees_the_progress_of_a_running_memories_build(app):
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-12T1{pid}:00:00")
    owner = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    other = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    held = _HeldInference([json.dumps(
        {"action": "answer", "keep": True, "title": "Beach day",
         "description": "An afternoon by the water.", "drop_photo_ids": []}
    )])
    app.state.inference_override = held
    try:
        owner.post("/organize/memories/rebuild")
        assert held.entered.wait(timeout=WAIT_S)

        seen_by_other = other.get("/organize/memories/progress")
        seen_by_owner = owner.get("/organize/memories/progress")
    finally:
        held.release.set()
        app.state.await_build()

    assert "Building memories" not in seen_by_other.text
    assert "Building memories" in visible_text(seen_by_owner.text)


def _counts(app, account_id: int) -> tuple[int, int]:
    row = app.state.context.conn.execute(
        "SELECT tokens_granted, tokens_spent FROM accounts WHERE id = ?", (account_id,)
    ).fetchone()
    return row["tokens_granted"], row["tokens_spent"]


def _tokens_left(app, account_id: int) -> int:
    granted, spent = _counts(app, account_id)
    return max(0, app.state.context.settings.free_tokens + granted - spent)


def _set_spent(app, account_id: int, spent: int) -> None:
    app.state.context.conn.execute(
        "UPDATE accounts SET tokens_spent = ? WHERE id = ?", (spent, account_id))


def _empty(app, account_id: int) -> None:
    _set_spent(app, account_id, app.state.context.settings.free_tokens)


@pytest.fixture
def fake_model(monkeypatch) -> FakeInferenceClient:
    fake = FakeInferenceClient(responses=[ROUTE_NONE] * 4, streams=[[ANSWER]] * 4)
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (fake, "fake"))
    return fake


def _marker(client: TestClient) -> str:
    session = client.cookies.get(SESSION_COOKIE)
    if session is None:
        return ""
    return hmac.new(session.encode("ascii"), b"ivms777 csrf", hashlib.sha256).hexdigest()


def _chat(client: TestClient, question: str) -> tuple[str, dict]:
    body = client.get("/chat/stream", params={"q": question, "csrf": _marker(client)}).text
    deltas: list[str] = []
    done: dict = {}
    event = None
    for line in body.splitlines():
        if not line:
            event = None
        elif line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            data = json.loads(line[len("data: "):])
            if event == "done":
                done = data
            elif event is None:
                deltas.append(data["delta"])
    return "".join(deltas), done


def _saved_turns(app, owner_id: int) -> int:
    return app.state.context.conn.execute(
        "SELECT COUNT(*) FROM chat_messages m JOIN chat_sessions s ON s.id = m.session_id"
        " WHERE s.owner_id = ?", (owner_id,)
    ).fetchone()[0]


def _add_memory(app, owner_id: int) -> None:
    conn = app.state.context.conn
    ids = [add_photo(conn, owner_id=owner_id, content_hash=f"t22o{owner_id}p{n}",
                     shot_at=f"2025-07-12T1{n}:00:00") for n in range(3)]
    replace_memories(conn, owner_id, [Memory("Beach day", "Warm.", ids, "sig")])


class _Films:
    """`build_presentation` that records the account of every film it starts."""

    def __init__(self) -> None:
        self.owners: list[int] = []
        self._lock = threading.Lock()

    def __call__(self, conn, client, audio, owner_id, group_id, *, language, **kw) -> None:
        with self._lock:
            self.owners.append(owner_id)


@pytest.fixture
def films(app, monkeypatch) -> _Films:
    for owner_id in (ADMIN_ID, USER_ID):
        _add_memory(app, owner_id)
    runs = _Films()
    monkeypatch.setattr(Settings, "build_models_client", lambda self: object())
    monkeypatch.setattr("web.app.build_presentation", runs)
    return runs


def _finish_films(app) -> None:
    while (thread := app.state.feed_build_thread) is not None:
        thread.join(WAIT_S)
        if app.state.feed_build_thread is thread:
            return


def _prepare(app, client: TestClient, key: str = MEMORY, **form: str):
    response = client.post(f"/feed/{key}/prepare",
                           data={"lang": "en", "csrf": _marker(client), **form})
    _finish_films(app)
    return response


def test_the_first_account_opens_the_accounts_page(app):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)

    page = admin.get("/admin/accounts")

    assert page.status_code == 200
    assert LOGIN_B in visible_text(page.text)


def test_the_accounts_page_lists_each_account_with_its_date_and_tokens_left(app):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)
    app.state.context.conn.execute(
        "UPDATE accounts SET tokens_granted = 23, tokens_spent = 5 WHERE id = ?", (USER_ID,))
    created = app.state.context.conn.execute(
        "SELECT created_at FROM accounts WHERE id = ?", (USER_ID,)).fetchone()["created_at"]

    text = visible_text(admin.get("/admin/accounts").text)

    assert LOGIN_A in text
    assert LOGIN_B in text
    assert created[:10] in text
    assert "118" in text
    assert "unlimited" in text


def test_the_administrator_grants_tokens_to_an_account(app):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)

    granted = admin.post(f"/admin/accounts/{USER_ID}/tokens",
                         data={"amount": "20", "csrf": _marker(admin)})

    assert granted.status_code == 303
    assert urlsplit(granted.headers["location"]).path == "/admin/accounts"
    assert _counts(app, USER_ID) == (20, 0)
    assert _tokens_left(app, USER_ID) == 120


@pytest.mark.parametrize("amount", [
    pytest.param(1, id="lowest"),
    pytest.param(10_000, id="highest"),
])
def test_a_grant_at_the_amount_bounds_is_accepted(app, amount):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)

    granted = admin.post(f"/admin/accounts/{USER_ID}/tokens",
                         data={"amount": str(amount), "csrf": _marker(admin)})

    assert granted.status_code == 303
    assert _counts(app, USER_ID) == (amount, 0)


@pytest.mark.parametrize("amount", [
    pytest.param("0", id="zero"),
    pytest.param("10001", id="over-limit"),
    pytest.param("-5", id="negative"),
    pytest.param("2.5", id="fraction"),
    pytest.param("abc", id="text"),
    pytest.param("", id="empty"),
])
def test_a_grant_with_a_bad_amount_is_refused_and_changes_nothing(app, amount):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)

    refused = admin.post(f"/admin/accounts/{USER_ID}/tokens",
                         data={"amount": amount, "csrf": _marker(admin)})

    assert refused.status_code == 400
    assert _counts(app, USER_ID) == (0, 0)


def test_a_grant_to_an_unknown_account_is_404(app):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)

    refused = admin.post("/admin/accounts/999/tokens", data={"amount": "5", "csrf": _marker(admin)})

    assert refused.status_code == 404
    assert _counts(app, USER_ID) == (0, 0)


def test_a_non_administrator_gets_403_on_the_accounts_page(app):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    refused = user.get("/admin/accounts")

    assert refused.status_code == 403
    assert LOGIN_A not in visible_text(refused.text)


@pytest.mark.parametrize(("marker", "headers"), [
    pytest.param(None, {}, id="no-marker"),
    pytest.param("0" * 64, {}, id="wrong-marker"),
    pytest.param("valid", {"Sec-Fetch-Site": "cross-site"}, id="cross-site"),
    pytest.param("valid", {"Origin": "https://example.invalid"}, id="other-origin"),
])
def test_a_grant_without_the_same_origin_marker_is_403_and_changes_nothing(
        app, marker, headers):
    # Another site could grant tokens with the administrator's session cookie (bug-csrf).
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)
    form = {"amount": "50"}
    if marker is not None:
        form["csrf"] = _marker(admin) if marker == "valid" else marker

    refused = admin.post(f"/admin/accounts/{USER_ID}/tokens", data=form, headers=headers)

    assert refused.status_code == 403
    assert _counts(app, USER_ID) == (0, 0)


def test_the_grant_form_of_the_accounts_page_grants_tokens(app):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    _add_account(app, LOGIN_B, EMAIL_B)
    action = f"/admin/accounts/{USER_ID}/tokens"
    [form] = [f for f in forms(admin.get("/admin/accounts").text) if f.action == action]

    granted = admin.post(action, data={**form.hidden, "amount": "5"})

    assert granted.status_code == 303
    assert _counts(app, USER_ID) == (5, 0)


def test_a_non_administrator_grant_is_403_and_changes_nothing(app):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    refused = user.post(f"/admin/accounts/{USER_ID}/tokens",
                        data={"amount": "50", "csrf": _marker(user)})

    assert refused.status_code == 403
    assert _counts(app, USER_ID) == (0, 0)


def _nav_text(body: str) -> str:
    [nav] = Page(body).find_all("nav")
    return nav.text


def test_the_free_allowance_comes_from_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("IVMS777_FREE_TOKENS", "7")
    app = create_app(_login_settings(tmp_path))
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    page = user.get("/library")

    assert page.status_code == 200
    assert re.search(r"\b7 tokens\b", _nav_text(page.text))


def test_a_non_administrator_sees_its_tokens_left_in_the_nav_on_every_page(app):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    for page in SHELL_PAGES:
        response = user.get(page)
        assert response.status_code == 200, page
        assert re.search(r"\b100 tokens\b", _nav_text(response.text)), page


def test_each_chat_question_spends_one_token(app, fake_model):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    first, _ = _chat(user, QUESTION)
    second, _ = _chat(user, QUESTION)

    assert first == ANSWER
    assert second == ANSWER
    assert _counts(app, USER_ID) == (0, 2)
    assert _tokens_left(app, USER_ID) == 98


def test_a_question_answered_without_the_model_spends_one_token_too(app, fake_model):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    _chat(user, DIRECT_QUESTION)

    assert fake_model.calls == []
    assert _counts(app, USER_ID) == (0, 1)


def test_each_accepted_prepare_spends_one_token(app, films):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    accepted = _prepare(app, user)

    assert accepted.status_code == 303
    assert films.owners == [USER_ID]
    assert _counts(app, USER_ID) == (0, 1)
    assert _tokens_left(app, USER_ID) == 99


@pytest.mark.parametrize(("refused_key", "refused_form", "status"), [
    pytest.param(UNKNOWN_MEMORY, {}, 404, id="unknown-memory"),
    pytest.param(MEMORY, {"idea": "x" * (MAX_IDEA_CHARS + 1)}, 422, id="idea-too-long"),
])
def test_a_refused_prepare_spends_nothing(app, films, refused_key, refused_form, status):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    refused = _prepare(app, user, refused_key, **refused_form)
    accepted = _prepare(app, user)

    assert refused.status_code == status
    assert accepted.status_code == 303
    assert _counts(app, USER_ID) == (0, 1)


def test_a_question_with_no_tokens_left_gets_the_refusal(app, fake_model):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    _empty(app, USER_ID)

    answer, done = _chat(user, QUESTION)

    assert answer == NO_TOKENS
    assert done.get("error") is True
    assert done.get("no_tokens") is True


def test_a_question_with_no_tokens_left_asks_no_model_and_saves_no_turn(app, fake_model):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    _empty(app, USER_ID)

    _chat(user, QUESTION)

    assert fake_model.calls == []
    assert _saved_turns(app, USER_ID) == 0
    assert _tokens_left(app, USER_ID) == 0


def test_a_prepare_with_no_tokens_left_is_402_and_starts_no_film(app, films):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    _empty(app, USER_ID)

    refused = _prepare(app, user)

    assert refused.status_code == 402
    assert refused.json()["detail"] == NO_TOKENS
    assert films.owners == []
    assert app.state.feed_queued is None
    assert _tokens_left(app, USER_ID) == 0


def test_the_prepare_after_the_last_token_is_402(app, films):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    _set_spent(app, USER_ID, app.state.context.settings.free_tokens - 1)

    first = _prepare(app, user)
    second = _prepare(app, user)

    assert first.status_code == 303
    assert second.status_code == 402
    assert films.owners == [USER_ID]
    assert _tokens_left(app, USER_ID) == 0


def test_the_administrator_is_never_charged_or_refused(app, fake_model, films):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    _set_spent(app, ADMIN_ID, 1000)

    answer, done = _chat(admin, QUESTION)
    prepared = _prepare(app, admin)
    _chat(user, QUESTION)

    assert answer == ANSWER
    assert not done.get("no_tokens")
    assert prepared.status_code == 303
    assert films.owners == [ADMIN_ID]
    assert _counts(app, ADMIN_ID) == (0, 1000)
    assert _counts(app, USER_ID) == (0, 1)


def test_with_login_off_nothing_is_charged_and_the_accounts_page_is_404(
        settings, fake_model):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    owner = _client(create_app(settings))

    page = owner.get("/admin/accounts")
    grant = owner.post(f"/admin/accounts/{ADMIN_ID}/tokens", data={"amount": "5"})
    answer, done = _chat(owner, QUESTION)
    library = owner.get("/library")

    assert page.status_code == 404
    assert grant.status_code == 404
    assert answer == ANSWER
    assert not done.get("no_tokens")
    assert "token" not in _nav_text(library.text)


def test_a_cross_site_chat_request_spends_no_token(app, fake_model):
    # A page on another site could spend a user's token with one GET (security-finding-1).
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    user.get("/chat/stream", params={"q": QUESTION, "csrf": _marker(user)},
             headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})

    assert fake_model.calls == []
    assert _counts(app, USER_ID) == (0, 0)

    user.headers.update({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"})
    answer, _ = _chat(user, QUESTION)

    assert answer == ANSWER
    assert _counts(app, USER_ID) == (0, 1)


def test_a_chat_request_with_only_the_session_cookie_spends_no_token(app, fake_model):
    # Over plain HTTP a cross-site link sends no Sec-Fetch-Site and no Origin (finding-2).
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    user.get("/chat/stream", params={"q": QUESTION})

    assert fake_model.calls == []
    assert _counts(app, USER_ID) == (0, 0)


@pytest.mark.parametrize(("marker", "headers"), [
    pytest.param(None, {}, id="no-marker"),
    pytest.param("0" * 64, {}, id="wrong-marker"),
    pytest.param("valid", {"Sec-Fetch-Site": "cross-site"}, id="cross-site"),
])
def test_a_prepare_without_the_same_origin_marker_is_403_and_changes_nothing(
        app, films, marker, headers):
    _add_account(app, LOGIN_A, EMAIL_A)
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))
    form = {"lang": "en", "idea": "A slow walk by the sea"}
    if marker is not None:
        form["csrf"] = _marker(user) if marker == "valid" else marker

    refused = user.post(f"/feed/{MEMORY}/prepare", data=form, headers=headers)
    _finish_films(app)

    assert refused.status_code == 403
    assert films.owners == []
    assert _counts(app, USER_ID) == (0, 0)
    conn = app.state.context.conn
    assert read_idea(conn, group_id_for_album_key(conn, USER_ID, MEMORY)) == ""


def test_the_chat_done_event_carries_the_tokens_left_only_for_a_charged_account(
        app, fake_model):
    admin = _session_client(app, _add_account(app, LOGIN_A, EMAIL_A))
    user = _session_client(app, _add_account(app, LOGIN_B, EMAIL_B))

    _, user_done = _chat(user, QUESTION)
    _, admin_done = _chat(admin, QUESTION)

    assert user_done.get("tokens_left") == 99
    assert user_done.get("tokens_label") == "99 tokens"
    assert "tokens_left" not in admin_done
    assert "tokens_label" not in admin_done


EMAIL_A = "alice@example.com"
EMAIL_B = "bobby@example.org"
NEW_EMAIL = "alice.new@example.net"
NEW_PASSWORD = "brand-new-pass"
NEXT_TARGET = "/library?q=sea"
UNKNOWN_LOGIN = "nobody"
CREATED_AT = "2026-12-01T10:00:00+00:00"
CODE_TRIES = 5
RESEND_S = 60
DAILY_SENDS = 10
SIX_DIGITS = re.compile(r"(?<!\d)\d{6}(?!\d)")
GOOD_CHECK = "turnstile-passed"
BAD_CHECK = "turnstile-forged"
TURNSTILE_FIELD = "cf-turnstile-response"
CF_ACCOUNT = "0123456789abcdef0123456789abcdef"
CF_TOKEN = "cf-email-token-never-shown"
MAIL_FROM = "ivms777 <login@photos.example.com>"
DIFFERENT_REPEAT = "The two passwords differ."
EMAIL_TAKEN = "This email is used by another account."
WRONG_CODE = "The code is wrong or has expired."
NOT_SENT = "We could not send the email. Try again later."
NOT_A_ROBOT = "Confirm that you are not a robot and try again."
SAME_ANSWER = "If an account matches, we sent a code to its email."
PASSWORD_CHANGED = "Your password is changed. Log in with it."
EMAIL_KEYS = ("cloudflare_account_id", "cloudflare_email_token", "mail_from")


class _Mailbox:
    def __init__(self) -> None:
        self.sent: list[MailMessage] = []

    def send(self, message: MailMessage) -> None:
        self.sent.append(message)

    def to(self, address: str) -> list[MailMessage]:
        return [m for m in self.sent if m.to.strip().lower() == address.lower()]


class _Check:
    def passes(self, token: str, remote_ip: str | None) -> bool:
        return token == GOOD_CHECK


@pytest.fixture
def mailbox(app) -> _Mailbox:
    box = _Mailbox()
    app.state.context.mailer = box
    return box


def _add_account(app, login: str, email: str | None = None, password: str = PASSWORD) -> int:
    cursor = app.state.context.conn.execute(
        "INSERT INTO accounts(login, password_hash, created_at, email) VALUES (?, ?, ?, ?)",
        (login, hash_password(password), CREATED_AT, email))
    return int(cursor.lastrowid)


def _session_client(app, account_id: int) -> TestClient:
    token = start_session(app.state.context.conn, account_id)
    return _client(app, cookies={SESSION_COOKIE: token})


def _has_session(client: TestClient) -> bool:
    return client.get("/library").status_code == 200


def _location_path(response) -> str:
    return urlsplit(response.headers.get("location", "")).path


def _account_count(app) -> int:
    return app.state.context.conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]


def _email_of(app, account_id: int) -> str | None:
    row = app.state.context.conn.execute(
        "SELECT email FROM accounts WHERE id = ?", (account_id,)).fetchone()
    return row["email"] if row else None


def _email_of_login(app, login: str) -> str | None:
    row = app.state.context.conn.execute(
        "SELECT email FROM accounts WHERE login = ?", (login,)).fetchone()
    return row["email"] if row else None


def _password_hash(app, account_id: int) -> str:
    return app.state.context.conn.execute(
        "SELECT password_hash FROM accounts WHERE id = ?", (account_id,)).fetchone()[0]


def _age_codes(app, account_id: int, column: str, seconds: int) -> None:
    when = (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat(timespec="seconds")
    app.state.context.conn.execute(
        f"UPDATE account_codes SET {column} = ? WHERE account_id = ?", (when, account_id))


def _code(mailbox: _Mailbox, address: str) -> str:
    received = mailbox.to(address)
    assert received, f"no code email went to {address}"
    found = SIX_DIGITS.search(received[-1].text)
    assert found, "the code email holds no 6-digit code"
    return found.group()


def _other_code(code: str) -> str:
    return f"{(int(code) + 1) % 1_000_000:06d}"


def _post_login(client: TestClient, login: str, password: str = PASSWORD,
                next_target: str | None = None, **extra: str):
    form = {"login": login, "password": password, **extra}
    if next_target is not None:
        form["next"] = next_target
    return client.post("/login", data=form)


def _post_signup(client: TestClient, login: str, email: str, *, repeat: str | None = None,
                 **extra: str):
    return client.post("/signup", data={
        "login": login, "email": email, "password": PASSWORD,
        "password_repeat": PASSWORD if repeat is None else repeat, **extra})


def _forgot(client: TestClient, login: str, **extra: str):
    return client.post("/password/forgot", data={"login": login, **extra})


def _enter_code(client: TestClient, code: str):
    return client.post("/login/code", data={"code": code})


def _start_login(mailbox: _Mailbox, client: TestClient, login: str = LOGIN_A,
                 email: str = EMAIL_A) -> str:
    asked = _post_login(client, login)
    assert _location_path(asked) == "/login/code"
    return _code(mailbox, email)


def _shown(client: TestClient, response) -> str:
    if response.status_code in REDIRECTS:
        return visible_text(client.get(response.headers.get("location", "/login")).text)
    return visible_text(response.text)


def _submit(client: TestClient, form: str, **extra: str):
    if form == "login":
        return _post_login(client, LOGIN_A, **extra)
    if form == "signup":
        return _post_signup(client, LOGIN_B, EMAIL_B, **extra)
    return _forgot(client, LOGIN_A, **extra)


def test_create_account_asks_for_a_login_an_email_a_password_and_its_repeat(app):
    page = _client(app).get("/signup")

    fields = [f.fields for f in forms(page.text) if f.action == "/signup"]

    assert fields
    assert {"login", "email", "password", "password_repeat"} <= fields[0]


@pytest.mark.parametrize("repeat", [
    pytest.param(OTHER_PASSWORD, id="other-password"),
    pytest.param("", id="empty-repeat"),
    pytest.param(PASSWORD.upper(), id="other-case"),
])
def test_create_account_with_a_different_repeat_is_refused_and_makes_no_account(
        app, mailbox, repeat):
    person = _client(app)

    refused = _post_signup(person, LOGIN_A, EMAIL_A, repeat=repeat)

    assert refused.status_code == 400
    assert DIFFERENT_REPEAT in visible_text(refused.text)
    assert _account_count(app) == 0
    assert mailbox.sent == []
    assert not _has_session(person)


@pytest.mark.parametrize("email", [
    pytest.param("", id="missing"),
    pytest.param("alice.example.com", id="no-at"),
    pytest.param("ali ce@example.com", id="space"),
    pytest.param(f"{'a' * 243}@example.com", id="over-254-chars"),
])
def test_create_account_with_a_malformed_email_is_refused_and_makes_no_account(
        app, mailbox, email):
    refused = _post_signup(_client(app), LOGIN_A, email)

    assert refused.status_code == 400
    assert _account_count(app) == 0
    assert mailbox.sent == []


@pytest.mark.parametrize("typed", [
    pytest.param(EMAIL_A, id="as-typed"),
    pytest.param(f"  {EMAIL_A}  ", id="with-spaces"),
])
def test_a_new_account_gets_a_code_and_no_session_until_the_code_confirms_its_email(
        app, mailbox, typed):
    person = _client(app)

    created = _post_signup(person, LOGIN_A, typed)

    assert _location_path(created) == "/login/code"
    assert len(mailbox.to(EMAIL_A)) == 1
    assert not _has_session(person)
    confirmed = _enter_code(person, _code(mailbox, EMAIL_A))
    assert confirmed.status_code in REDIRECTS
    assert _has_session(person)
    assert _email_of_login(app, LOGIN_A) == EMAIL_A


def test_create_account_with_the_email_of_another_account_is_refused(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    refused = _post_signup(person, LOGIN_B, EMAIL_A.upper())

    assert refused.status_code == 400
    assert EMAIL_TAKEN in visible_text(refused.text)
    assert _account_count(app) == 1
    assert mailbox.sent == []
    assert not _has_session(person)


def test_the_right_password_sends_a_code_and_only_the_code_opens_the_session_at_next(
        app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    asked = _post_login(person, LOGIN_A, PASSWORD, NEXT_TARGET)

    assert _location_path(asked) == "/login/code"
    assert len(mailbox.to(EMAIL_A)) == 1
    assert not _has_session(person)
    code_page = visible_text(person.get("/login/code").text)
    assert EMAIL_A not in code_page
    assert "@example.com" in code_page
    opened = _enter_code(person, _code(mailbox, EMAIL_A))
    assert opened.status_code in REDIRECTS
    assert _local_target(opened.headers.get("location", "")) == NEXT_TARGET
    assert _has_session(person)


def test_the_code_step_never_returns_to_another_site(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    _post_login(person, LOGIN_A, PASSWORD, "https://evil.example/steal")

    opened = _enter_code(person, _code(mailbox, EMAIL_A))

    assert opened.status_code in REDIRECTS
    parts = urlsplit(opened.headers.get("location", ""))
    assert parts.netloc in ("", "testserver")
    assert parts.path == "/"


@pytest.mark.parametrize(("path", "form", "challenge"), [
    pytest.param("/login/code", {"code": "123456"}, None, id="code-without-challenge"),
    pytest.param("/login/code", {"code": "123456"}, "forged-challenge", id="code-forged-challenge"),
    pytest.param("/login/email", {"email": EMAIL_B}, None, id="email-without-challenge"),
])
def test_a_code_step_without_the_password_step_opens_nothing_and_goes_back_to_login(
        app, mailbox, path, form, challenge):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app, cookies={CHALLENGE_COOKIE: challenge} if challenge else None)

    response = person.post(path, data=form)

    assert _is_login_redirect(response)
    assert not _has_session(person)
    assert mailbox.sent == []


def test_the_right_code_after_four_wrong_ones_still_opens_the_session(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    code = _start_login(mailbox, person)

    wrong = [_enter_code(person, _other_code(code)).status_code for _ in range(CODE_TRIES - 1)]
    opened = _enter_code(person, code)

    assert wrong == [401] * (CODE_TRIES - 1)
    assert opened.status_code in REDIRECTS
    assert _has_session(person)


def test_a_wrong_and_an_expired_code_open_nothing_and_get_the_same_message(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    late_id = _add_account(app, LOGIN_B, EMAIL_B)
    wrong_client, late_client = _client(app), _client(app)
    wrong_code = _start_login(mailbox, wrong_client)
    late_code = _start_login(mailbox, late_client, LOGIN_B, EMAIL_B)
    _age_codes(app, late_id, "expires_at", 1)

    wrong = _enter_code(wrong_client, _other_code(wrong_code))
    late = _enter_code(late_client, late_code)

    assert wrong.status_code == 401
    assert late.status_code == 401
    assert WRONG_CODE in visible_text(wrong.text)
    assert WRONG_CODE in visible_text(late.text)
    assert not _has_session(wrong_client)
    assert not _has_session(late_client)


def test_a_used_code_opens_no_second_session(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    first = _client(app)
    code = _start_login(mailbox, first)
    challenge = first.cookies.get(CHALLENGE_COOKIE)
    assert challenge
    assert _enter_code(first, code).status_code in REDIRECTS
    replay = _client(app, cookies={CHALLENGE_COOKIE: challenge})

    _enter_code(replay, code)

    assert not _has_session(replay)


def test_the_fifth_wrong_code_ends_the_attempt_and_login_starts_again(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    code = _start_login(mailbox, person)
    for _ in range(CODE_TRIES - 1):
        assert _enter_code(person, _other_code(code)).status_code == 401

    fifth = _enter_code(person, _other_code(code))
    _enter_code(person, code)

    assert _is_login_redirect(fifth)
    assert not _has_session(person)


def test_send_again_after_the_cooldown_sends_a_new_code_and_the_old_one_stops_working(
        app, mailbox):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    old = _start_login(mailbox, person)
    _age_codes(app, account_id, "sent_at", RESEND_S + 1)

    person.post("/login/code/resend")

    assert len(mailbox.to(EMAIL_A)) == 2
    new = _code(mailbox, EMAIL_A)
    assert _enter_code(person, old).status_code == 401
    assert _enter_code(person, new).status_code in REDIRECTS
    assert _has_session(person)


def test_send_again_within_sixty_seconds_sends_nothing(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    code = _start_login(mailbox, person)

    person.post("/login/code/resend")

    assert len(mailbox.to(EMAIL_A)) == 1
    assert _enter_code(person, code).status_code in REDIRECTS


def test_the_eleventh_code_email_in_a_day_is_not_sent(app, mailbox):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    _start_login(mailbox, person)
    for _ in range(DAILY_SENDS - 1):
        _age_codes(app, account_id, "sent_at", RESEND_S + 1)
        person.post("/login/code/resend")
    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS
    _age_codes(app, account_id, "sent_at", RESEND_S + 1)

    person.post("/login/code/resend")

    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS


def test_an_account_without_an_email_adds_one_confirmed_by_a_code_at_login(app, mailbox):
    account_id = _add_account(app, LOGIN_A)
    person = _client(app)

    asked = _post_login(person, LOGIN_A)
    given = person.post("/login/email", data={"email": EMAIL_A})

    assert _location_path(asked) == "/login/email"
    assert _location_path(given) == "/login/code"
    assert _email_of(app, account_id) is None
    assert not _has_session(person)
    opened = _enter_code(person, _code(mailbox, EMAIL_A))
    assert opened.status_code in REDIRECTS
    assert _has_session(person)
    assert _email_of(app, account_id) == EMAIL_A


@pytest.mark.parametrize("email", [
    pytest.param(EMAIL_B, id="another-accounts-email"),
    pytest.param("alice.example.com", id="malformed"),
])
def test_an_account_without_an_email_cannot_add_a_taken_or_malformed_one(app, mailbox, email):
    account_id = _add_account(app, LOGIN_A)
    _add_account(app, LOGIN_B, EMAIL_B)
    person = _client(app)
    asked = _post_login(person, LOGIN_A)
    assert _location_path(asked) == "/login/email"

    refused = person.post("/login/email", data={"email": email})

    assert refused.status_code == 400
    assert mailbox.sent == []
    assert _email_of(app, account_id) is None
    assert not _has_session(person)


@pytest.mark.parametrize("typed", [
    pytest.param(EMAIL_A, id="as-stored"),
    pytest.param(EMAIL_A.upper(), id="other-case"),
])
def test_the_login_field_takes_the_confirmed_email(app, mailbox, typed):
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    asked = _post_login(person, typed)

    assert _location_path(asked) == "/login/code"
    assert _enter_code(person, _code(mailbox, EMAIL_A)).status_code in REDIRECTS
    assert _has_session(person)


def test_an_email_with_another_accounts_password_is_refused_and_sends_no_code(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    _add_account(app, LOGIN_B, EMAIL_B, OTHER_PASSWORD)

    refused = _post_login(_client(app), EMAIL_A, OTHER_PASSWORD)
    own = _post_login(_client(app), EMAIL_A, PASSWORD)

    assert refused.status_code == 401
    assert mailbox.to(EMAIL_B) == []
    assert _location_path(own) == "/login/code"


def test_forgot_password_answers_the_same_for_a_known_an_unknown_and_an_emailless_name(
        app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    _add_account(app, LOGIN_B)
    answers = {}

    for name in (LOGIN_A, UNKNOWN_LOGIN, LOGIN_B):
        client = _client(app)
        response = _forgot(client, name)
        answers[name] = (response.status_code, _shown(client, response).replace(name, ""))

    assert SAME_ANSWER in answers[LOGIN_A][1]
    assert answers[UNKNOWN_LOGIN] == answers[LOGIN_A]
    assert answers[LOGIN_B] == answers[LOGIN_A]
    assert [m.to.lower() for m in mailbox.sent] == [EMAIL_A]


@pytest.mark.parametrize("name", [
    pytest.param(LOGIN_A, id="by-login"),
    pytest.param(EMAIL_A.upper(), id="by-email"),
])
def test_a_reset_code_with_a_new_password_sets_it_and_ends_every_session(app, mailbox, name):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    open_elsewhere = _session_client(app, account_id)
    person = _client(app)
    _forgot(person, name)

    reset = person.post("/password/reset", data={
        "code": _code(mailbox, EMAIL_A), "password": NEW_PASSWORD,
        "password_repeat": NEW_PASSWORD})

    assert _is_login_redirect(reset)
    assert PASSWORD_CHANGED in visible_text(person.get(reset.headers["location"]).text)
    assert not _has_session(open_elsewhere)
    assert _post_login(_client(app), LOGIN_A, PASSWORD).status_code == 401
    assert _location_path(_post_login(_client(app), LOGIN_A, NEW_PASSWORD)) == "/login/code"


@pytest.mark.parametrize(("change", "status"), [
    pytest.param(lambda code: {"code": _other_code(code)}, 401, id="wrong-code"),
    pytest.param(lambda code: {"password_repeat": OTHER_PASSWORD}, 400, id="different-repeat"),
    pytest.param(lambda code: {"password": SHORT_PASSWORD, "password_repeat": SHORT_PASSWORD},
                 400, id="short-password"),
])
def test_a_reset_with_a_wrong_code_or_a_bad_new_password_changes_nothing(
        app, mailbox, change, status):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    open_elsewhere = _session_client(app, account_id)
    before = _password_hash(app, account_id)
    person = _client(app)
    _forgot(person, LOGIN_A)
    code = _code(mailbox, EMAIL_A)

    refused = person.post("/password/reset", data={
        "code": code, "password": NEW_PASSWORD, "password_repeat": NEW_PASSWORD,
        **change(code)})

    assert refused.status_code == status
    assert _password_hash(app, account_id) == before
    assert _has_session(open_elsewhere)


def _password_form(here: TestClient, **change: str) -> dict[str, str]:
    return {"current_password": PASSWORD, "password": NEW_PASSWORD,
            "password_repeat": NEW_PASSWORD, "csrf": _marker(here), **change}


def test_the_account_page_changes_the_password_and_ends_only_the_other_sessions(app):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    here, elsewhere = _session_client(app, account_id), _session_client(app, account_id)
    page = here.get("/account")
    fields = [f.fields for f in forms(page.text) if f.action == "/account/password"]
    assert fields
    assert {"current_password", "password", "password_repeat"} <= fields[0]

    changed = here.post("/account/password", data=_password_form(here))

    assert changed.status_code < 400
    assert password_matches(NEW_PASSWORD, _password_hash(app, account_id))
    assert _has_session(here)
    assert not _has_session(elsewhere)


@pytest.mark.parametrize(("change", "status"), [
    pytest.param({"current_password": OTHER_PASSWORD}, 400, id="wrong-current"),
    pytest.param({"password_repeat": OTHER_PASSWORD}, 400, id="different-repeat"),
    pytest.param({"csrf": ""}, 403, id="no-marker"),
])
def test_a_refused_password_change_changes_nothing_and_ends_no_session(app, change, status):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    here, elsewhere = _session_client(app, account_id), _session_client(app, account_id)
    before = _password_hash(app, account_id)

    refused = here.post("/account/password", data=_password_form(here, **change))

    assert refused.status_code == status
    assert _password_hash(app, account_id) == before
    assert _has_session(elsewhere)


def test_a_new_email_becomes_the_account_email_only_after_its_code(app, mailbox):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    here = _session_client(app, account_id)

    asked = here.post("/account/email",
                      data={"email": NEW_EMAIL, "password": PASSWORD, "csrf": _marker(here)})

    assert _location_path(asked) == "/login/code"
    assert _email_of(app, account_id) == EMAIL_A
    confirmed = _enter_code(here, _code(mailbox, NEW_EMAIL))
    assert _location_path(confirmed) == "/account"
    assert _email_of(app, account_id) == NEW_EMAIL


@pytest.mark.parametrize(("change", "status"), [
    pytest.param({"email": EMAIL_B}, 400, id="another-accounts-email"),
    pytest.param({"password": OTHER_PASSWORD}, 400, id="wrong-password"),
    pytest.param({"csrf": ""}, 403, id="no-marker"),
])
def test_a_refused_email_change_sends_no_code_and_keeps_the_email(app, mailbox, change, status):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    _add_account(app, LOGIN_B, EMAIL_B)
    here = _session_client(app, account_id)

    refused = here.post("/account/email", data={
        "email": NEW_EMAIL, "password": PASSWORD, "csrf": _marker(here), **change})

    assert refused.status_code == status
    assert mailbox.sent == []
    assert _email_of(app, account_id) == EMAIL_A


def test_a_passed_turnstile_check_lets_the_login_reach_the_code_page(app, mailbox):
    app.state.context.turnstile = _Check()
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    asked = _post_login(person, LOGIN_A, **{TURNSTILE_FIELD: GOOD_CHECK})

    assert _location_path(asked) == "/login/code"
    assert len(mailbox.to(EMAIL_A)) == 1


@pytest.mark.parametrize("form", ["login", "signup", "forgot"])
def test_a_failed_turnstile_check_is_refused_with_no_code_account_or_session(
        app, mailbox, form):
    app.state.context.turnstile = _Check()
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    refused = _submit(person, form, **{TURNSTILE_FIELD: BAD_CHECK})

    assert refused.status_code == 400
    assert NOT_A_ROBOT in visible_text(refused.text)
    assert mailbox.sent == []
    assert _account_count(app) == 1
    assert not _has_session(person)


@pytest.mark.parametrize("form", ["login", "signup", "forgot"])
def test_without_the_email_settings_the_account_forms_refuse_and_open_nothing(app, form):
    app.state.context.mailer = None
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    refused = _submit(person, form)

    assert refused.status_code == 503
    assert EMAIL_NOT_SET_UP in visible_text(refused.text)
    assert _account_count(app) == 1
    assert not _has_session(person)


@pytest.mark.parametrize("given", [
    pytest.param({}, id="none-set"),
    pytest.param({"cloudflare_account_id": CF_ACCOUNT}, id="account-id-only"),
])
def test_the_app_logs_the_missing_email_settings_at_start(tmp_path, caplog, given):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True, **given)

    with caplog.at_level(logging.ERROR):
        create_app(settings)

    logged = " ".join(r.getMessage() for r in caplog.records
                      if r.levelno >= logging.ERROR).lower()
    assert [key for key in EMAIL_KEYS if key not in given and key not in logged] == []
    assert [key for key in given if key in logged] == []
    assert CF_ACCOUNT not in caplog.text


def test_a_refused_cloudflare_send_shows_the_try_later_message_and_never_the_token(
        app, caplog):
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={
            "success": False, "errors": [{"code": 10000, "message": "Authentication error"}]})

    app.state.context.mailer = CloudflareMailer(
        CF_ACCOUNT, SecretStr(CF_TOKEN), MAIL_FROM, transport=httpx.MockTransport(refuse))
    _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)

    with caplog.at_level(logging.DEBUG):
        refused = _post_login(person, LOGIN_A)

    assert refused.status_code == 503
    assert NOT_SENT in visible_text(refused.text)
    assert not _has_session(person)
    assert CF_TOKEN not in refused.text
    assert CF_TOKEN not in caplog.text
    assert CF_TOKEN not in "\n".join(app.state.context.conn.iterdump())


def test_a_russian_page_shows_the_code_page_and_sends_the_code_email_in_russian(
        app, mailbox):
    person = _client(app)
    store_language(person, "ru")

    created = _post_signup(person, LOGIN_A, EMAIL_A)

    received = mailbox.to(EMAIL_A)
    assert received
    assert has_cyrillic(f"{received[-1].subject} {received[-1].text}")
    assert _location_path(created) == "/login/code"
    assert has_cyrillic(visible_text(person.get("/login/code").text))


def test_the_code_email_reads_in_the_language_of_its_account(app, mailbox):
    _add_account(app, LOGIN_A, EMAIL_A)
    russian = _add_account(app, LOGIN_B, EMAIL_B)
    set_setting(app.state.context.conn, russian, "ui_language", "ru")

    _post_login(_client(app), LOGIN_B)

    received = mailbox.to(EMAIL_B)
    assert received
    assert has_cyrillic(f"{received[-1].subject} {received[-1].text}")


CHALLENGE_S = 30 * 60
STOLEN_PASSWORD = "attacker-chose-this"


def _change_email(app, mailbox: _Mailbox, account_id: int, email: str = NEW_EMAIL) -> None:
    here = _session_client(app, account_id)
    asked = here.post("/account/email",
                      data={"email": email, "password": PASSWORD, "csrf": _marker(here)})
    assert _location_path(asked) == "/login/code"
    _enter_code(here, _code(mailbox, email))
    assert _email_of(app, account_id) == email


def _change_password_on_the_account_page(app, mailbox: _Mailbox, account_id: int) -> None:
    here = _session_client(app, account_id)
    here.post("/account/password", data=_password_form(here))
    assert password_matches(NEW_PASSWORD, _password_hash(app, account_id))


def _reset_password(app, mailbox: _Mailbox, account_id: int) -> None:
    person = _client(app)
    _forgot(person, LOGIN_A)
    person.post("/password/reset", data={
        "code": _code(mailbox, EMAIL_A), "password": NEW_PASSWORD,
        "password_repeat": NEW_PASSWORD})
    assert password_matches(NEW_PASSWORD, _password_hash(app, account_id))


def test_a_challenge_older_than_thirty_minutes_takes_no_code_and_sends_no_new_one(
        app, mailbox):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    code = _start_login(mailbox, person)
    challenge = person.cookies.get(CHALLENGE_COOKIE)
    assert challenge
    _age_codes(app, account_id, "created_at", CHALLENGE_S + 60)
    _age_codes(app, account_id, "sent_at", RESEND_S + 1)

    resent = person.post("/login/code/resend")
    entered = _enter_code(_client(app, cookies={CHALLENGE_COOKIE: challenge}), code)

    assert _is_login_redirect(resent)
    assert len(mailbox.to(EMAIL_A)) == 1
    assert _is_login_redirect(entered)
    assert not _has_session(person)


def test_new_logins_a_reset_and_resends_share_the_daily_limit_of_ten_code_emails(
        app, mailbox):
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    for _ in range(5):
        _start_login(mailbox, _client(app))
    _forgot(_client(app), LOGIN_A)
    person = _client(app)
    _start_login(mailbox, person)
    for _ in range(3):
        _age_codes(app, account_id, "sent_at", RESEND_S + 1)
        person.post("/login/code/resend")
    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS

    refused = _post_login(_client(app), LOGIN_A)

    assert refused.status_code == 429
    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS


def test_ten_code_emails_to_one_address_refuse_an_eleventh_signup_to_it(app, mailbox):
    for n in range(DAILY_SENDS):
        assert _location_path(_post_signup(_client(app), f"user{n:02d}", EMAIL_A)) == "/login/code"
    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS

    refused = _post_signup(_client(app), "user99", EMAIL_A)

    assert refused.status_code == 429
    assert len(mailbox.to(EMAIL_A)) == DAILY_SENDS
    assert _account_count(app) == DAILY_SENDS


def test_a_login_code_sent_to_the_old_email_opens_no_session_after_an_email_change(
        app, mailbox):
    # sec-s1: a login challenge kept its address after the account's email changed.
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    stale = _client(app)
    old_code = _start_login(mailbox, stale)
    _change_email(app, mailbox, account_id)

    _enter_code(stale, old_code)

    assert not _has_session(stale)


def test_the_first_email_step_refuses_an_account_that_has_an_email_by_now(app, mailbox):
    # sec-s1: /login/email let a stale challenge give an account a second address.
    account_id = _add_account(app, LOGIN_A)
    stale = _client(app)
    assert _location_path(_post_login(stale, LOGIN_A)) == "/login/email"
    _change_email(app, mailbox, account_id, EMAIL_A)

    stale.post("/login/email", data={"email": EMAIL_B})

    assert mailbox.to(EMAIL_B) == []
    assert _email_of(app, account_id) == EMAIL_A
    assert not _has_session(stale)


@pytest.mark.parametrize("change", [
    pytest.param(_change_password_on_the_account_page, id="account-page"),
    pytest.param(_reset_password, id="reset"),
])
def test_a_password_change_ends_the_open_login_of_the_account(app, mailbox, change):
    # sec-s1: a login started with the old password still opened a session after it changed.
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    stale = _client(app)
    login_code = _start_login(mailbox, stale)
    change(app, mailbox, account_id)

    _enter_code(stale, login_code)

    assert not _has_session(stale)


@pytest.mark.parametrize("change", [
    pytest.param(_change_email, id="email-change"),
    pytest.param(_change_password_on_the_account_page, id="password-change"),
])
def test_a_reset_code_sent_before_a_credential_change_sets_no_password(app, mailbox, change):
    # sec-s2: a reset code to the old address still set a password after the change.
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    stale = _client(app)
    _forgot(stale, LOGIN_A)
    reset_code = _code(mailbox, EMAIL_A)
    change(app, mailbox, account_id)
    before = _password_hash(app, account_id)

    stale.post("/password/reset", data={
        "code": reset_code, "password": STOLEN_PASSWORD, "password_repeat": STOLEN_PASSWORD})

    assert _password_hash(app, account_id) == before


class _Unreachable:
    def send(self, message: MailMessage) -> None:
        raise MailNotSent("Cloudflare could not be reached")


def _ask_for_the_reset_code_again(app, client: TestClient, wrong_code: str):
    return client.post("/password/reset/resend")


def _enter_five_wrong_reset_codes(app, client: TestClient, wrong_code: str):
    form = {"code": wrong_code, "password": NEW_PASSWORD, "password_repeat": NEW_PASSWORD}
    for _ in range(CODE_TRIES - 1):
        client.post("/password/reset", data=form)
    return client.post("/password/reset", data=form)


def _ask_again_after_five_wrong_codes(app, client: TestClient, wrong_code: str):
    _enter_five_wrong_reset_codes(app, client, wrong_code)
    return client.post("/password/reset/resend")


def _ask_again_when_the_email_fails(app, client: TestClient, wrong_code: str):
    app.state.context.conn.execute("UPDATE account_codes SET sent_at = ?", ((
        datetime.now(UTC) - timedelta(seconds=RESEND_S + 1)).isoformat(timespec="seconds"),))
    app.state.context.mailer = _Unreachable()
    return client.post("/password/reset/resend")


def _ask_again_past_the_daily_limit(app, client: TestClient, wrong_code: str):
    app.state.context.conn.execute("UPDATE account_codes SET sends = ?, sent_at = ?", (
        DAILY_SENDS,
        (datetime.now(UTC) - timedelta(seconds=RESEND_S + 1)).isoformat(timespec="seconds")))
    return client.post("/password/reset/resend")


@pytest.mark.parametrize("follow_up", [
    pytest.param(_ask_for_the_reset_code_again, id="resend"),
    pytest.param(_enter_five_wrong_reset_codes, id="fifth-wrong-code"),
    pytest.param(_ask_again_after_five_wrong_codes, id="resend-after-the-challenge-ended"),
    pytest.param(_ask_again_when_the_email_fails, id="resend-when-the-email-fails"),
    pytest.param(_ask_again_past_the_daily_limit, id="resend-past-the-daily-limit"),
])
def test_forgot_password_follow_ups_answer_the_same_for_a_known_and_an_unknown_name(
        app, mailbox, follow_up):
    # sec-s3: the reset page's resend and its try limit told a real account from none.
    _add_account(app, LOGIN_A, EMAIL_A)
    known, unknown = _client(app), _client(app)
    _forgot(known, LOGIN_A)
    _forgot(unknown, UNKNOWN_LOGIN)
    wrong_code = _other_code(_code(mailbox, EMAIL_A))

    answers = [follow_up(app, client, wrong_code) for client in (known, unknown)]

    seen = [(a.status_code, _location_path(a), visible_text(a.text)) for a in answers]
    assert seen[0] == seen[1]


def test_forgot_password_requests_cannot_use_up_the_login_codes_of_an_account(app, mailbox):
    # sec-s4: anyone who knew a login name could block its logins for a day.
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    for _ in range(DAILY_SENDS):
        _age_codes(app, account_id, "sent_at", RESEND_S + 1)
        _forgot(_client(app), LOGIN_A)
    sent_before = len(mailbox.to(EMAIL_A))

    asked = _post_login(_client(app), LOGIN_A)

    assert _location_path(asked) == "/login/code"
    assert len(mailbox.to(EMAIL_A)) == sent_before + 1
    assert len(mailbox.to(EMAIL_A)) <= DAILY_SENDS


class _HeldMailbox(_Mailbox):
    def __init__(self) -> None:
        super().__init__()
        self.hold_next = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def send(self, message: MailMessage) -> None:
        if self.hold_next:
            self.hold_next = False
            self.entered.set()
            self.release.wait(WAIT_S)
        super().send(message)


def test_two_resends_at_the_same_moment_send_one_new_code(app):
    # sec-s6: the resend wait was checked before the send and recorded after it.
    held = _HeldMailbox()
    app.state.context.mailer = held
    account_id = _add_account(app, LOGIN_A, EMAIL_A)
    person = _client(app)
    _start_login(held, person)
    challenge = person.cookies.get(CHALLENGE_COOKIE)
    assert challenge
    _age_codes(app, account_id, "sent_at", RESEND_S + 1)
    held.hold_next = True
    first = threading.Thread(target=lambda: _client(
        app, cookies={CHALLENGE_COOKIE: challenge}).post("/login/code/resend"))
    first.start()
    try:
        assert held.entered.wait(WAIT_S)
        _client(app, cookies={CHALLENGE_COOKIE: challenge}).post("/login/code/resend")
    finally:
        held.release.set()
        first.join(WAIT_S)

    assert not first.is_alive()
    assert len(held.to(EMAIL_A)) == 2


def test_two_first_email_steps_to_one_address_at_once_stay_within_its_daily_limit(app):
    # sec-s7: a reserved first email was not counted for its address until after the send.
    held = _HeldMailbox()
    app.state.context.mailer = held
    for n in range(DAILY_SENDS - 1):
        assert _location_path(_post_signup(_client(app), f"user{n:02d}", EMAIL_B)) == "/login/code"
    first, second = _client(app), _client(app)
    for login, client in (("pavel", first), ("quinn", second)):
        _add_account(app, login)
        assert _location_path(_post_login(client, login)) == "/login/email"
    held.hold_next = True
    waiting = threading.Thread(target=lambda: first.post("/login/email", data={"email": EMAIL_B}))
    waiting.start()
    try:
        assert held.entered.wait(WAIT_S)
        second.post("/login/email", data={"email": EMAIL_B})
    finally:
        held.release.set()
        waiting.join(WAIT_S)

    assert not waiting.is_alive()
    assert len(held.to(EMAIL_B)) == DAILY_SENDS


def test_a_failed_first_email_opens_no_code_step_and_can_be_tried_again(app, mailbox):
    account_id = _add_account(app, LOGIN_A)
    person = _client(app)
    assert _location_path(_post_login(person, LOGIN_A)) == "/login/email"
    app.state.context.mailer = _Unreachable()

    failed = person.post("/login/email", data={"email": EMAIL_A})
    challenge = person.cookies.get(CHALLENGE_COOKIE)
    assert challenge
    code_page = _client(app, cookies={CHALLENGE_COOKIE: challenge}).get("/login/code")
    app.state.context.mailer = mailbox
    _age_codes(app, account_id, "sent_at", RESEND_S + 1)
    again = person.post("/login/email", data={"email": EMAIL_A})

    assert failed.status_code == 503
    assert _is_login_redirect(code_page)
    assert _location_path(again) == "/login/code"
    assert _enter_code(person, _code(mailbox, EMAIL_A)).status_code in REDIRECTS
    assert _has_session(person)
    assert _email_of(app, account_id) == EMAIL_A
