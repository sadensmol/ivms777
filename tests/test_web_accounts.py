"""Accounts through the HTTP routes (design §3.2): the login gate and its switch, create
account, log in, log out, sessions across a restart, the first account's library,
isolation between accounts, shared files on a folder delete and long jobs per account."""

import json
import threading
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from fastapi.testclient import TestClient

from config import Settings
from inference.fakes import FakeInferenceClient
from ingest.pipeline import drain_pass
from ingest.receive import receive
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab
from ingest.worker import drain, thumbnail_handler
from storage.keys import content_key
from tests.factories import add_face, add_face_group, add_person, add_photo, add_upload
from tests.fixtures import jpeg_bytes_with_exif, sha
from tests.pages import Page, visible_text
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


def _sign_up(client: TestClient, login: str, password: str = PASSWORD):
    return client.post("/signup", data={"login": login, "password": password})


def _log_in(client: TestClient, login: str, password: str, next_target: str | None = None):
    form = {"login": login, "password": password}
    url = "/login"
    if next_target is not None:
        form["next"] = next_target
        url = f"/login?next={quote(next_target, safe='')}"
    return client.post(url, data=form)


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




def test_a_page_without_a_session_goes_to_login_and_returns_to_the_same_query(app):
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    visitor = _client(app)

    asked = visitor.get("/library?q=beach")

    assert _is_login_redirect(asked)
    next_target = parse_qs(urlsplit(asked.headers["location"]).query)["next"][0]
    assert next_target == "/library?q=beach"
    login_page = visitor.get(asked.headers["location"])
    assert login_page.status_code == 200
    assert _asks_for_a_password(login_page.text)
    back = _log_in(visitor, LOGIN_A, PASSWORD, next_target)
    assert back.status_code in REDIRECTS
    assert _local_target(back.headers["location"]) == "/library?q=beach"


@pytest.mark.parametrize(
    "target",
    [
        pytest.param("https://evil.example/steal", id="absolute"),
        pytest.param("//evil.example/steal", id="protocol-relative"),
    ],
)
def test_login_never_returns_to_another_site(app, target):
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS

    back = _log_in(_client(app), LOGIN_A, PASSWORD, target)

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




def test_create_account_with_an_eight_character_password_logs_the_person_in(app):
    person = _client(app)

    created = _sign_up(person, LOGIN_A, PASSWORD)

    assert created.status_code in REDIRECTS
    library = person.get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)


def test_create_account_refuses_a_login_taken_in_another_case(app):
    assert _sign_up(_client(app), LOGIN_A, PASSWORD).status_code in REDIRECTS
    second = _client(app)

    refused = _sign_up(second, LOGIN_A.upper(), OTHER_PASSWORD)

    assert refused.status_code not in REDIRECTS
    assert _asks_for_a_password(refused.text)
    assert _is_login_redirect(second.get("/library"))
    assert _log_in(_client(app), LOGIN_A.upper(), OTHER_PASSWORD).status_code not in REDIRECTS
    assert _log_in(_client(app), LOGIN_A, PASSWORD).status_code in REDIRECTS


def test_create_account_refuses_a_password_shorter_than_eight_characters(app):
    person = _client(app)

    refused = _sign_up(person, LOGIN_A, SHORT_PASSWORD)

    assert refused.status_code not in REDIRECTS
    assert _asks_for_a_password(refused.text)
    assert _is_login_redirect(person.get("/library"))
    assert _log_in(_client(app), LOGIN_A, SHORT_PASSWORD).status_code not in REDIRECTS




def test_log_in_with_the_right_pair_opens_the_app(app):
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    person = _client(app)

    logged_in = _log_in(person, LOGIN_A, PASSWORD)

    assert logged_in.status_code in REDIRECTS
    library = person.get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)


def test_a_wrong_password_and_an_unknown_login_get_the_same_refusal(app):
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    wrong_client, unknown_client = _client(app), _client(app)
    unknown_login = "nobody"

    wrong = _log_in(wrong_client, LOGIN_A, OTHER_PASSWORD)
    unknown = _log_in(unknown_client, unknown_login, OTHER_PASSWORD)

    assert wrong.status_code not in REDIRECTS
    assert _asks_for_a_password(wrong.text)
    assert wrong.status_code == unknown.status_code
    assert wrong.text.replace(LOGIN_A, "") == unknown.text.replace(unknown_login, "")
    assert _is_login_redirect(wrong_client.get("/library"))
    assert _is_login_redirect(unknown_client.get("/library"))




def test_log_out_sends_the_next_page_request_to_login(app):
    person = _client(app)
    assert _sign_up(person, LOGIN_A).status_code in REDIRECTS
    assert person.get("/library").status_code == 200

    person.post("/logout")

    assert _is_login_redirect(person.get("/library"))


def test_a_cookie_kept_from_before_log_out_opens_nothing(app):
    person = _client(app)
    assert _sign_up(person, LOGIN_A).status_code in REDIRECTS
    kept = dict(person.cookies)

    person.post("/logout")

    assert _is_login_redirect(_client(app, cookies=kept).get("/library"))




def test_a_session_survives_an_app_restart(login_settings):
    person = _client(create_app(login_settings))
    assert _sign_up(person, LOGIN_A).status_code in REDIRECTS
    kept = dict(person.cookies)

    restarted = create_app(login_settings)

    library = _client(restarted, cookies=kept).get("/library")
    assert library.status_code == 200
    assert LOGIN_A in visible_text(library.text)
    assert _is_login_redirect(_client(restarted).get("/library"))




def test_the_first_account_owns_the_library_already_on_the_device(app, seeded):
    first = _client(app)
    assert _sign_up(first, LOGIN_A).status_code in REDIRECTS
    second = _client(app)
    assert _sign_up(second, LOGIN_B).status_code in REDIRECTS

    assert _shows_photo(first.get("/library").text, seeded["photo"])
    assert first.get(f"/thumb/{seeded['photo']}").status_code == 200
    assert PERSON_NAME in visible_text(first.get("/people").text)
    assert not _shows_photo(second.get("/library").text, seeded["photo"])




def test_another_account_lists_none_of_the_first_accounts_photos_or_people(app, seeded):
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    other = _client(app)
    assert _sign_up(other, LOGIN_B).status_code in REDIRECTS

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
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    other = _client(app)
    assert _sign_up(other, LOGIN_B).status_code in REDIRECTS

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
    assert _sign_up(_client(app), LOGIN_A).status_code in REDIRECTS
    other = _client(app)
    assert _sign_up(other, LOGIN_B).status_code in REDIRECTS

    sent = _upload_as(other, "Shared", data)

    assert sent["status"] == "stored"
    assert sent["photo_id"] != a_photo
    assert _shows_photo(other.get("/library").text, sent["photo_id"])


def test_another_accounts_folder_delete_keeps_the_first_accounts_photo_and_files(app):
    ctx = app.state.context
    a_photo, data = _receive_photo(app)
    first = _client(app)
    assert _sign_up(first, LOGIN_A).status_code in REDIRECTS
    other = _client(app)
    assert _sign_up(other, LOGIN_B).status_code in REDIRECTS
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
    owner = _client(app)
    assert _sign_up(owner, LOGIN_A).status_code in REDIRECTS
    other = _client(app)
    assert _sign_up(other, LOGIN_B).status_code in REDIRECTS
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
