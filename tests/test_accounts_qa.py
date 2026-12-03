"""App-wide model choices and the login switch (TECH-43)."""

import re

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from config import Settings
from db.connection import connect, migrate
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from tests.factories import add_photo
from web.app import create_app

CAPTION_KEY = "qwen3-vl-4b"
SCHEMA_BEFORE_ACCOUNTS = 16
OTHER_OWNER = 2


def _settings(tmp_path, **overrides) -> Settings:
    return Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", **overrides,
    )


@pytest.fixture
def fake_models_service(monkeypatch) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile="mac")))._transport
    service = ModelsClient("http://modelsvc", transport=transport)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    return service


def _checked(body: str) -> set[str]:
    return set(re.findall(r'value="([^"]+)"[^>]*checked', body)) | set(
        re.findall(r'checked[^>]*value="([^"]+)"', body)
    )


def _stages(conn, photo_id: int) -> set[str]:
    return {
        row["stage"]
        for row in conn.execute("SELECT stage FROM jobs WHERE photo_id = ?", (photo_id,))
    }


# --- AC9: model choices are app-wide ------------------------------------------


def test_a_model_switch_requeues_the_photos_of_every_account(tmp_path, fake_models_service):
    settings = _settings(tmp_path, require_login=False)
    app = create_app(settings)
    conn = app.state.context.conn
    own_photo = add_photo(conn, owner_id=settings.owner_id, content_hash="a" * 8)
    other_photo = add_photo(conn, owner_id=OTHER_OWNER, content_hash="b" * 8)

    response = TestClient(app).post("/settings/models", data={"slot": "caption", "key": CAPTION_KEY})

    assert response.status_code == 200
    assert _stages(conn, own_photo) == {"caption", "caption_embed"}
    assert _stages(conn, other_photo) == {"caption", "caption_embed"}


def test_a_model_choice_stored_before_accounts_is_kept_for_every_account(
    tmp_path, fake_models_service
):
    settings = _settings(tmp_path, require_login=False, owner_id=OTHER_OWNER)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    old = connect(settings.db_path)
    migrate(old)
    old.execute(
        "INSERT INTO app_settings(owner_id, key, value, updated_at)"
        " VALUES (1, 'model_slot.caption', ?, '2026-01-01T00:00:00')",
        (CAPTION_KEY,),
    )
    old.execute(f"PRAGMA user_version = {SCHEMA_BEFORE_ACCOUNTS}")
    old.close()

    body = TestClient(create_app(settings)).get("/settings/models").text

    assert CAPTION_KEY in _checked(body)


# --- AC15: the login switch ---------------------------------------------------


def test_require_login_false_from_the_environment_keeps_the_single_owner_app(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IVMS777_REQUIRE_LOGIN", "false")
    settings = _settings(tmp_path)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    assert getattr(settings, "require_login", None) is False
    client = TestClient(create_app(settings), follow_redirects=False)
    assert client.get("/library").status_code == 200
    started = client.post("/api/upload/start", json={"root_label": "Solo"})
    assert started.status_code == 200
    row = client.app.state.context.conn.execute(
        "SELECT owner_id FROM uploads WHERE id = ?", (started.json()["upload_id"],)
    ).fetchone()
    assert row["owner_id"] == settings.owner_id


def test_an_unreadable_require_login_value_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("IVMS777_REQUIRE_LOGIN", "maybe")

    refused = False
    try:
        _settings(tmp_path)
    except ValidationError:
        refused = True

    assert refused
