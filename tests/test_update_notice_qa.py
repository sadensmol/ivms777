"""The update notice (TECH-43): `GET /api/status` and `python -m web.notice`."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import Settings
from web.app import create_app

REPO = Path(__file__).resolve().parent.parent
VERSION = "qa-build-2"
NOTICE_TIMEOUT_S = 60


@pytest.fixture
def login_settings(tmp_path) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )


def _post_notice(data_dir: Path, seconds: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "IVMS777_DATA_DIR": str(data_dir),
        "IVMS777_USE_FAKE_EMBEDDER": "true",
        "IVMS777_USE_FAKE_INFERENCE": "true",
        "IVMS777_MODELS_BASE_URL": "http://models.invalid:9000",
    }
    return subprocess.run(
        [sys.executable, "-m", "web.notice", "update", "--in", seconds],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=NOTICE_TIMEOUT_S,
        check=False,
    )


# --- AC11: the planned update ---------------------------------------------------


def test_a_posted_notice_shows_in_the_status_without_a_session(login_settings):
    with TestClient(create_app(login_settings)) as visitor:
        before = visitor.get("/api/status")
        assert before.status_code == 200
        assert before.json()["update_at"] is None

        posted = _post_notice(login_settings.data_dir, "20")

        assert posted.returncode == 0, posted.stderr[-2000:]
        after = visitor.get("/api/status")
        assert after.status_code == 200
        assert after.json()["update_at"] is not None


def test_a_notice_with_an_unreadable_delay_is_refused_and_stores_nothing(login_settings):
    with TestClient(create_app(login_settings)) as visitor:
        posted = _post_notice(login_settings.data_dir, "abc")

        status = visitor.get("/api/status")
        assert status.status_code == 200
        assert status.json()["update_at"] is None
        assert posted.returncode != 0


# --- AC13: the version that runs ------------------------------------------------


def test_the_status_names_the_deployed_version_without_a_session(tmp_path, monkeypatch):
    monkeypatch.setenv("IVMS777_VERSION", VERSION)
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )

    with TestClient(create_app(settings)) as visitor:
        status = visitor.get("/api/status")

    assert status.status_code == 200
    assert status.json()["version"] == VERSION
