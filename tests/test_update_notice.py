"""The planned-update notice (design §13): `web/notice.py`."""

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from db.settings import APP_SCOPE, get_setting, set_setting
from web.app import create_app
from web.notice import NOTICE_KEY, clear_update, main, planned_update, post_update

DELAY_S = 20


def test_a_posted_notice_is_the_planned_update(conn):
    before = datetime.now(UTC)

    post_update(conn, DELAY_S)

    update_at = planned_update(conn)
    assert update_at is not None
    assert before + timedelta(seconds=DELAY_S - 1) <= update_at
    assert update_at <= datetime.now(UTC) + timedelta(seconds=DELAY_S)


def test_a_cleared_notice_plans_nothing(conn):
    post_update(conn, DELAY_S)

    clear_update(conn)

    assert planned_update(conn) is None


def test_a_notice_older_than_five_minutes_is_ignored(conn):
    stale = datetime.now(UTC) - timedelta(minutes=6)
    set_setting(conn, APP_SCOPE, NOTICE_KEY, stale.isoformat(timespec="seconds"))

    assert planned_update(conn) is None


def test_the_command_stores_the_notice(settings, conn, monkeypatch):
    monkeypatch.setattr("config.get_settings", lambda: settings)

    assert main(["update", "--in", str(DELAY_S)]) == 0

    assert get_setting(conn, APP_SCOPE, NOTICE_KEY) is not None


def test_a_new_app_clears_the_notice_of_the_restart(settings, conn):
    post_update(conn, DELAY_S)

    with TestClient(create_app(settings)) as client:
        status = client.get("/api/status").json()

    assert status["update_at"] is None


def test_the_status_names_the_configured_version(settings):
    settings.version = "abc1234"

    with TestClient(create_app(settings)) as client:
        assert client.get("/api/status").json()["version"] == "abc1234"
