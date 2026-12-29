"""The ⚙ settings popup: `/settings/models` (design §13, §4.1), and the anemica address
and caller token the administrator saves there (TECH-216, §5.1).

The app is built against a fake `ModelsClient` that speaks the real service API
(over `FakeBackend`), so the routes are exercised end to end without a model.
"""

import difflib
import json
import logging
import stat

import pytest
from fastapi.testclient import TestClient

from accounts.store import create_account, csrf_token, start_session
from config import Settings
from db.connection import connect, migrate
from db.settings import APP_SCOPE, get_setting
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends import build_backend
from modelsvc.backends.fake import FakeBackend
from tests.factories import add_photo
from tests.pages import Page, forms, visible_text
from web.accounts_api import SESSION_COOKIE
from web.app import create_app

OTHER_OWNER = 2
SCHEMA_BEFORE_ACCOUNTS = 16


def _service_client(profile: str) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile=profile)))._transport
    return ModelsClient("http://modelsvc", transport=transport)


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    service = _service_client(settings.profile)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    app = create_app(settings)
    with TestClient(app) as tc:
        tc.app_state = app.state
        tc.service = service
        yield tc


@pytest.fixture
def cloud_client(tmp_path, monkeypatch):
    settings = Settings(
        data_dir=tmp_path, profile="cloud", use_fake_embedder=True, use_fake_inference=True,
        require_login=False,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    service = _service_client("cloud")
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    with TestClient(create_app(settings)) as tc:
        tc.service = service
        yield tc


def _checked(body: str) -> set[str]:
    return {e.attrs["value"] for e in Page(body).find_all("input")
            if "checked" in e.attrs and "value" in e.attrs}


def _entry_text(body: str, key: str) -> str:
    """The visible text of the model-list entry whose choice is `key`."""
    entry = None
    for element in Page(body).elements:
        if element.tag == "li":
            entry = element
        elif element.tag == "input" and element.attrs.get("value") == key and entry:
            return entry.text
    raise AssertionError(f"no entry offers {key}")


def _switch_buttons(body: str) -> list:
    return [b for b in Page(body).find_all("button") if b.text == "Switch"]


def test_the_fragment_shows_every_slot(client):
    text = visible_text(client.get("/settings/models").text)
    for label in ("Image embeddings", "Caption text", "Captions", "Planner"):
        assert label in text


def test_the_active_model_is_the_checked_one(client):
    body = client.get("/settings/models").text
    assert "gemma4-E2B" in _checked(body)
    assert "siglip2-so400m-384" in _checked(body)


def test_a_stored_choice_wins_over_the_default(client):
    client.post("/settings/models", data={"slot": "planner", "key": "qwen3-4b-2507"})
    assert "qwen3-4b-2507" in _checked(client.get("/settings/models").text)


def test_a_partly_downloaded_entry_says_what_is_left_to_fetch(client, monkeypatch):
    # `caption`/`planner` share one GGUF and differ only by the vision projector,
    # so the SAME displayed model reads "on disk" in one slot and offers a full
    # 5.8 GB download in the other. The popup must say what is actually missing.
    real = client.service.catalog
    entry = next(e for e in real()["entries"] if e["key"] == "qwen3-vl-8b" and e["slot"] == "caption")
    have = 4795 * 1024 * 1024

    def partly(**kw):
        payload = real(**kw)
        for e in payload["entries"]:
            if (e["slot"], e["key"]) == ("caption", "qwen3-vl-8b"):
                e["download"] = {"state": "absent", "bytes": have, "total": 0, "error": None}
        return payload

    monkeypatch.setattr(client.service, "catalog", partly)
    text = visible_text(client.get("/settings/models").text)
    assert "4.7 GB already on disk" in text
    assert "1.1 GB still to fetch" in text
    assert entry["size_mb"] == 5900  # weights 4795 + the F16 projector 1105


def test_entries_show_size_cost_and_whether_the_cost_is_measured(client):
    text = visible_text(client.get("/settings/models").text)
    assert "3400 MB" in text
    assert "estimated" in text


def test_a_downloaded_model_says_so_and_an_absent_one_offers_download(client):
    body = client.get("/settings/models").text
    assert "on disk" in visible_text(body)
    assert "Download" in Page(body).buttons()


def test_selecting_another_model_states_what_it_re_runs(client):
    add_photo(client.app_state.context.conn, content_hash="a" * 8)
    add_photo(client.app_state.context.conn, content_hash="b" * 8)
    text = visible_text(client.get("/settings/models?select=caption:qwen3-vl-4b").text)
    assert "caption" in text and "caption_embed" in text
    assert "2 photos" in text


def test_the_planner_slot_has_no_re_run_cost(client):
    add_photo(client.app_state.context.conn, content_hash="a" * 8)
    text = visible_text(client.get("/settings/models?select=planner:qwen3-4b-2507").text)
    assert "re-runs nothing" in text
    assert "1 photos" not in text


def test_switch_is_disabled_until_the_model_is_on_disk(client):
    before = _switch_buttons(client.get("/settings/models?select=caption:qwen3-vl-4b").text)
    client.post("/settings/models/download", data={"slot": "caption", "key": "qwen3-vl-4b"})
    after = _switch_buttons(client.get("/settings/models?select=caption:qwen3-vl-4b").text)
    assert [("disabled" in b.attrs) for b in before] == [True]
    assert [("disabled" in b.attrs) for b in after] == [False]


def test_switching_stores_the_choice_and_pushes_it_to_the_service(client):
    resp = client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})
    assert resp.status_code == 200
    conn = client.app_state.context.conn
    assert get_setting(conn, APP_SCOPE, "model_slot.caption") == "qwen3-vl-4b"
    assert client.service.models_state()["slots"]["caption"] == "qwen3-vl-4b"
    assert "qwen3-vl-4b" in _checked(resp.text)


def test_switching_requeues_the_invalidated_stages(client):
    conn = client.app_state.context.conn
    pid = add_photo(conn, content_hash="a" * 8)
    client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})
    stages = {
        r["stage"] for r in conn.execute("SELECT stage FROM jobs WHERE photo_id = ?", (pid,))
    }
    assert stages == {"caption", "caption_embed"}


def test_a_model_switch_requeues_the_photos_of_every_account(client):
    conn = client.app_state.context.conn
    own_photo = add_photo(conn, owner_id=1, content_hash="a" * 8)
    other_photo = add_photo(conn, owner_id=OTHER_OWNER, content_hash="b" * 8)

    client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})

    for photo_id in (own_photo, other_photo):
        stages = {r["stage"] for r in conn.execute(
            "SELECT stage FROM jobs WHERE photo_id = ?", (photo_id,))}
        assert stages == {"caption", "caption_embed"}, photo_id


def test_a_model_choice_stored_before_accounts_is_kept_for_every_account(
    tmp_path, monkeypatch
):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=False,
        owner_id=OTHER_OWNER,
    )
    service = _service_client(settings.profile)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    old = connect(settings.db_path)
    migrate(old)
    old.execute(
        "INSERT INTO app_settings(owner_id, key, value, updated_at)"
        " VALUES (1, 'model_slot.caption', 'qwen3-vl-4b', '2026-01-01T00:00:00')"
    )
    old.execute(f"PRAGMA user_version = {SCHEMA_BEFORE_ACCOUNTS}")
    old.close()

    body = TestClient(create_app(settings)).get("/settings/models").text

    assert "qwen3-vl-4b" in _checked(body)


def test_an_unknown_model_is_a_400_and_changes_nothing(client):
    resp = client.post("/settings/models", data={"slot": "caption", "key": "nope"})
    assert resp.status_code == 400
    assert get_setting(client.app_state.context.conn, APP_SCOPE, "model_slot.caption") is None


def test_cloud_slots_render_read_only_and_refuse_a_switch(cloud_client):
    body = cloud_client.get("/settings/models").text
    assert "not switchable" in visible_text(body).lower()
    assert not Page(body).find_all("input", type="radio")
    resp = cloud_client.post("/settings/models", data={"slot": "caption", "key": "qwen2.5vl-7b"})
    assert resp.status_code == 400


def test_download_starts_and_the_fragment_shows_the_new_state(client):
    resp = client.post(
        "/settings/models/download", data={"slot": "caption", "key": "qwen3-vl-4b"}
    )
    assert resp.status_code == 200
    entry = _entry_text(resp.text, "qwen3-vl-4b")
    assert "on disk" in entry or "%" in entry


def test_download_of_an_unknown_model_is_a_400(client):
    assert (
        client.post("/settings/models/download", data={"slot": "caption", "key": "x"}).status_code
        == 400
    )


def test_the_resources_poll_re_pushes_slots_the_service_lost(client):
    # The service holds no DB (design §4.1): after a restart it is back on the
    # profile defaults, and the next poll must put the user's choice back.
    client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})
    client.service.set_slots({"caption": "gemma4-E2B"})  # simulate a restart
    client.get("/api/resources")
    assert client.service.models_state()["slots"]["caption"] == "qwen3-vl-4b"


def test_the_resources_poll_does_not_push_when_they_already_agree(client):
    pushed = []
    original = client.service.set_slots
    client.service.set_slots = lambda slots, **kw: (pushed.append(slots), original(slots, **kw))[1]
    client.get("/api/resources")
    assert pushed == []


# `voice` is automatic: the service routes it per request (design §4.1), so a
# routed voice differs from the app's resolved default and must never be pushed back.
ROUTED_VOICES = ["voxcpm2", "silero-v4-ru"]


def _record_pushes(service) -> list[dict]:
    pushed = []
    original = service.set_slots
    service.set_slots = lambda slots, **kw: (pushed.append(slots), original(slots, **kw))[1]
    return pushed


@pytest.mark.parametrize("voice", ROUTED_VOICES)
def test_the_resources_poll_leaves_a_routed_voice_alone(client, voice):
    client.service.set_slots({"voice": voice})
    pushed = _record_pushes(client.service)
    client.get("/api/resources")
    client.get("/api/resources")
    assert pushed == []
    assert client.service.models_state()["slots"]["voice"] == voice


@pytest.mark.parametrize("voice", ROUTED_VOICES)
def test_the_resources_poll_restores_a_lost_caption_but_not_the_voice(client, voice):
    client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})
    client.service.set_slots({"caption": "gemma4-E2B", "voice": voice})
    pushed = _record_pushes(client.service)
    client.get("/api/resources")
    slots = client.service.models_state()["slots"]
    assert slots["caption"] == "qwen3-vl-4b"
    assert slots["voice"] == voice
    assert len(pushed) == 1
    assert "voice" not in pushed[0]


@pytest.mark.parametrize("voice", ROUTED_VOICES)
def test_a_settings_switch_does_not_push_the_voice(client, voice):
    client.service.set_slots({"voice": voice})
    pushed = _record_pushes(client.service)
    client.post("/settings/models", data={"slot": "caption", "key": "qwen3-vl-4b"})
    assert len(pushed) == 1
    assert pushed[0]["caption"] == "qwen3-vl-4b"
    assert "voice" not in pushed[0]
    assert client.service.models_state()["slots"]["voice"] == voice


@pytest.mark.parametrize("voice", ROUTED_VOICES)
def test_the_resources_poll_never_pushes_on_cloud(cloud_client, voice):
    cloud_client.service.set_slots({"voice": voice})
    pushed = _record_pushes(cloud_client.service)
    cloud_client.get("/api/resources")
    cloud_client.get("/api/resources")
    assert pushed == []


def test_the_bar_names_the_models_the_slots_actually_hold(client):
    client.post("/settings/models", data={"slot": "planner", "key": "qwen3-4b-2507"})
    client.get("/api/resources")  # re-push, so the service agrees
    from models.resources import display_names

    assert display_names(
        ["llm"],
        planner_model="qwen3-4b-2507",
        caption_model="gemma4-E2B",
        embed_model="siglip2-so400m-384",
        text_embed_model="nomic-1.5",
    ) == ["qwen3-4b-2507"]


def _polls(body: str) -> bool:
    return any("every" in e.attrs.get("hx-trigger", "") for e in Page(body).elements)


def test_the_nav_opens_settings_in_place_without_a_link(client):
    page = Page(client.get("/library").text)
    buttons = page.find_all("button", aria_label="Settings")
    assert len(buttons) == 1, "the ⚙ must be in the nav on every page"
    # An overlay pushes no history entry and changes no URL (§13.1). hx-select is
    # inherited from the nav, so it must be unset or the popup opens empty.
    assert "href" not in buttons[0].attrs
    assert buttons[0].attrs.get("hx-get") == "/settings/models"
    assert buttons[0].attrs.get("hx-select") == "unset"
    assert page.find_all("dialog")


def test_the_fragment_does_not_poll_when_nothing_is_downloading(client):
    assert not _polls(client.get("/settings/models").text)


def test_the_fragment_polls_while_a_download_is_in_flight(client, monkeypatch):
    real = client.service.catalog

    def downloading(**kw):
        payload = real(**kw)
        for entry in payload["entries"]:
            if entry["key"] == "qwen3-vl-4b":
                entry["download"] = {
                    "state": "downloading", "bytes": 512, "total": 1024, "error": None
                }
        return payload

    monkeypatch.setattr(client.service, "catalog", downloading)
    body = client.get("/settings/models").text
    assert _polls(body)
    assert "50%" in visible_text(body)


def test_a_dead_models_service_still_lists_the_catalog(client, monkeypatch):
    def dead(**kw):
        raise ConnectionError("models service is down")

    monkeypatch.setattr(client.service, "catalog", dead)
    body = client.get("/settings/models").text
    assert "unreachable" in visible_text(body)
    assert "gemma4-E2B" in {e.attrs.get("value") for e in Page(body).find_all("input")}


# --- TECH-216: the anemica address and caller token in Settings --------------------------

PAIR_HOST = "anemica-settings-qa.example.invalid"
PAIR_URL = f"https://{PAIR_HOST}"
CALLER_TOKEN = "ak_live_qa_settings_caller_token_7Qf29xK4"
TOKEN_HINT = "9xK4"
PAIR = {"url": PAIR_URL, "token": CALLER_TOKEN}
OLD_PAIR = {"url": "https://anemica-old-qa.example.invalid",
            "token": "ak_live_qa_old_caller_token_Zz81"}
OTHER_HOST = "anemica-other-qa.example.invalid"
OTHER_TOKEN = "ak_live_qa_other_caller_token_Mm55"
R2_ENDPOINT = "https://qa-account-0123.r2.cloudflarestorage.example.invalid"
R2_KEY_ID = "QAREADONLYKEYID0123456789"
R2_SECRET = "qa-r2-secret-access-key-0123456789abcdef"
SAVE_PAIR = "/settings/video"
CLEAR_PAIR = "/settings/video/clear"
ADMIN_LOGIN = "anna_admin"
USER_LOGIN = "ben_user"
PASSWORD = "pass8chr"
OWNER_ONLY = 0o600


def _pair_app(settings: Settings, monkeypatch):
    """The app over the real models service, which reads the same data folder."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    models = Settings(data_dir=settings.data_dir, profile="mac", use_fake_embedder=False,
                      anemica_url=None, anemica_api_key=None, anemica_r2_endpoint=R2_ENDPOINT,
                      anemica_r2_access_key_id=R2_KEY_ID, anemica_r2_secret_access_key=R2_SECRET)
    transport = TestClient(create_models_app(build_backend(models)))._transport
    service = ModelsClient("http://modelsvc", transport=transport)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    return create_app(settings)


@pytest.fixture
def pair_client(settings, monkeypatch):
    with TestClient(_pair_app(settings, monkeypatch)) as tc:
        yield tc


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    app = _pair_app(settings, monkeypatch)
    conn = app.state.context.conn
    admin = create_account(conn, ADMIN_LOGIN, PASSWORD)
    user = create_account(conn, USER_LOGIN, PASSWORD)
    return settings, _signed_in(app, admin.id), _signed_in(app, user.id)


def _signed_in(app, account_id: int) -> TestClient:
    session = start_session(app.state.context.conn, account_id)
    return TestClient(app, follow_redirects=False, cookies={SESSION_COOKIE: session})


def _marker(browser: TestClient) -> str:
    return csrf_token(browser.cookies[SESSION_COOKIE])


def _write_pair(settings: Settings, pair: dict[str, str]) -> None:
    settings.video_service_path.write_text(json.dumps(pair), encoding="utf-8")


def _saved_pair(settings: Settings) -> dict | None:
    path = settings.video_service_path
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {key: stored.get(key) for key in PAIR}


def _added_text(page: str, before: str) -> str:
    """The words `page` shows that `before` does not, such as a refusal's reason."""
    old, new = visible_text(before).lower().split(), visible_text(page).lower().split()
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    return " ".join(" ".join(new[start:end])
                    for tag, _, _, start, end in matcher.get_opcodes()
                    if tag in ("insert", "replace"))


def test_a_saved_pair_is_kept_private_and_only_its_last_4_token_characters_show(
        pair_client, settings, caplog):
    caplog.set_level(logging.DEBUG)

    saved = pair_client.post(SAVE_PAIR, data=PAIR)
    page = pair_client.get("/settings/models").text
    database = "\n".join(pair_client.app.state.context.conn.iterdump())

    assert saved.status_code == 200, saved.status_code
    assert _saved_pair(settings) == PAIR
    assert stat.S_IMODE(settings.video_service_path.stat().st_mode) == OWNER_ONLY
    assert TOKEN_HINT in visible_text(page)
    for shown in (saved.text, page, caplog.text, database):
        assert CALLER_TOKEN not in shown
        assert PAIR_HOST not in shown


def test_a_refused_save_echoes_neither_the_address_nor_the_token(pair_client, settings, caplog):
    caplog.set_level(logging.DEBUG)

    refused = pair_client.post(SAVE_PAIR, data={"url": f"http://{PAIR_HOST}",
                                                "token": CALLER_TOKEN})

    assert 400 <= refused.status_code < 500, refused.status_code
    for shown in (refused.text, caplog.text):
        assert CALLER_TOKEN not in shown
        assert PAIR_HOST not in shown
    assert _saved_pair(settings) is None


def test_clear_removes_the_saved_pair(pair_client, settings):
    _write_pair(settings, PAIR)

    cleared = pair_client.post(CLEAR_PAIR)
    page = pair_client.get("/settings/models").text

    assert cleared.status_code == 200, cleared.status_code
    assert not settings.video_service_path.exists()
    assert TOKEN_HINT not in visible_text(page)


@pytest.mark.parametrize(("url", "token", "reason"), [
    pytest.param(f"http://{OTHER_HOST}", OTHER_TOKEN, "address", id="http-address"),
    pytest.param(OTHER_HOST, OTHER_TOKEN, "address", id="no-scheme"),
    pytest.param("https://", OTHER_TOKEN, "address", id="no-host"),
    pytest.param(f"https://{OTHER_HOST}", "", "token", id="empty-token"),
    pytest.param(f"https://{OTHER_HOST}", "   ", "token", id="blank-token"),
    pytest.param(f"https://{OTHER_HOST}", "ak live token", "token", id="space-inside-token"),
])
def test_a_bad_address_or_token_is_refused_with_the_reason_and_the_pair_in_use_stays(
        pair_client, settings, url, token, reason):
    first = pair_client.post(SAVE_PAIR, data=PAIR)
    assert (first.status_code, _saved_pair(settings)) == (200, PAIR)
    before = pair_client.get("/settings/models").text

    refused = pair_client.post(SAVE_PAIR, data={"url": url, "token": token})

    assert 400 <= refused.status_code < 500, refused.status_code
    assert reason in _added_text(refused.text, before), visible_text(refused.text)
    assert _saved_pair(settings) == PAIR


@pytest.mark.parametrize("token", [
    pytest.param("ak_live_tökén_7Qf2", id="non-ascii"),
    pytest.param("ak_live_\x7f_7Qf2", id="control-character"),
])
def test_a_token_an_http_header_cannot_carry_is_refused(pair_client, settings, token):
    # A non-ASCII token was saved, then every video call of the models service was a 500.
    refused = pair_client.post(SAVE_PAIR, data={"url": PAIR_URL, "token": token})

    assert refused.status_code == 400, refused.status_code
    assert _saved_pair(settings) is None


def test_an_https_address_with_a_port_and_a_path_is_saved(pair_client, settings):
    pair = {"url": f"{PAIR_URL}:8443/v1", "token": CALLER_TOKEN}

    saved = pair_client.post(SAVE_PAIR, data=pair)

    assert saved.status_code == 200, saved.status_code
    assert _saved_pair(settings) == pair


def test_only_the_administrator_is_offered_the_pair_section(accounts):
    _, admin, user = accounts

    admin_page = admin.get("/settings/models")
    user_page = user.get("/settings/models")

    assert {SAVE_PAIR, CLEAR_PAIR} <= Page(admin_page.text).targets()
    assert user_page.status_code == 200, user_page.status_code
    assert not {SAVE_PAIR, CLEAR_PAIR} & Page(user_page.text).targets()


def test_the_administrator_saves_the_pair_through_the_settings_form(accounts):
    settings, admin, _ = accounts
    found = [form for form in forms(admin.get("/settings/models").text)
             if form.action == SAVE_PAIR]
    assert len(found) == 1, found
    assert {"url", "token"} <= found[0].fields

    saved = admin.post(SAVE_PAIR, data={**found[0].hidden, **PAIR})

    assert saved.status_code == 200, saved.status_code
    assert _saved_pair(settings) == PAIR


@pytest.mark.parametrize(("route", "form"), [
    pytest.param(SAVE_PAIR, PAIR, id="save"),
    pytest.param(CLEAR_PAIR, {}, id="clear"),
])
def test_a_non_administrator_gets_403_and_the_pair_in_use_stays(accounts, route, form):
    settings, _, user = accounts
    _write_pair(settings, OLD_PAIR)

    refused = user.post(route, data={**form, "csrf": _marker(user)})

    assert refused.status_code == 403, refused.status_code
    assert _saved_pair(settings) == OLD_PAIR


@pytest.mark.parametrize(("marker", "headers"), [
    pytest.param(False, {}, id="no-marker"),
    pytest.param(True, {"Sec-Fetch-Site": "cross-site"}, id="cross-site"),
])
def test_a_save_from_another_site_is_403_and_stores_nothing(accounts, marker, headers):
    settings, admin, _ = accounts
    form = {**PAIR, "csrf": _marker(admin)} if marker else dict(PAIR)

    refused = admin.post(SAVE_PAIR, data=form, headers=headers)

    assert refused.status_code == 403, refused.status_code
    assert _saved_pair(settings) is None
