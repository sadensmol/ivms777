"""The ⚙ settings popup: `/settings/models` (design §13, §4.1).

The app is built against a fake `ModelsClient` that speaks the real service API
(over `FakeBackend`), so the routes are exercised end to end without a model.
"""

import pytest
from fastapi.testclient import TestClient

from config import Settings
from db.connection import connect, migrate
from db.settings import APP_SCOPE, get_setting
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from tests.factories import add_photo
from tests.pages import Page, visible_text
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
