"""Settings keep the anemica pair while a video job can still need it (design §5.1, §13):
the 409 of Save and Clear, and the film link it carries. The models client is
`FakeVideoModels` (tests/test_video.py)."""

import json
import threading
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from accounts.store import csrf_token
from config import Settings
from feed import video as video_module
from feed.video import VideoStorage
from storage.local import LocalStorage
from tests.pages import Page, visible_text
from tests.sessions import sign_up
from tests.test_video import JOB, FakeVideoModels, insert_attempt, make_ready_film
from web.accounts_api import CSRF_HEADER, SESSION_COOKIE
from web.app import create_app

MAKE_VIDEO = "/feed/memory-0/video"
SAVE_PAIR = "/settings/video"
PAIR = {"url": "https://anemica-pair-guard.example.invalid", "token": "ak_live_guard_7Qf29xK4"}
BEING_MADE_LINE = "a video is being made"
PASSWORD = "pass8chr"
QUICK_SHOTS = (1.0, 1.0)
WAIT_S = 10.0
JOB_WAIT_S = 45.0


def _stores(settings: Settings) -> VideoStorage:
    return VideoStorage(audio=LocalStorage(settings.audio_dir),
                        originals=LocalStorage(settings.originals_dir),
                        derived=LocalStorage(settings.thumb_dir),
                        videos=LocalStorage(settings.videos_dir))


def _wait_until(check: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def _app(settings: Settings, monkeypatch, fake: FakeVideoModels):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: fake)
    return create_app(settings)


def _settle(app, fake: FakeVideoModels) -> None:
    fake.release.set()
    _wait_until(lambda: not getattr(app.state, "feed_slot_busy", False), timeout=JOB_WAIT_S)


def _saved_pair(settings: Settings) -> dict | None:
    path = settings.video_service_path
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {key: stored.get(key) for key in PAIR}


def _refusal_text(response) -> str:
    return " ".join(visible_text(response.text).split()).lower()


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(video_module, "POLL_SECONDS", 0.0, raising=False)


def _signed_up(app, login: str) -> TestClient:
    browser = TestClient(app, follow_redirects=False)
    assert sign_up(browser, login, PASSWORD).status_code == 303
    browser.headers[CSRF_HEADER] = csrf_token(browser.cookies[SESSION_COOKIE])
    return browser


def test_the_pair_refusal_links_no_film_of_another_account(tmp_path, monkeypatch):
    # The link opened another account's film page: a 404 with no Cancel.
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True)
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    anna, ben = _signed_up(app, "guard_anna"), _signed_up(app, "guard_ben")
    make_ready_film(app.state.context.conn, _stores(settings), owner_id=2, seconds=QUICK_SHOTS)
    try:
        ben.post(MAKE_VIDEO, data={"lang": "en"})
        assert held.entered.wait(WAIT_S), "ben's job never asked for a clip"
        refused = anna.post(SAVE_PAIR, data=PAIR)
    finally:
        _settle(app, held)

    assert refused.status_code == 409, refused.status_code
    assert BEING_MADE_LINE in _refusal_text(refused)
    assert not [target for target in Page(refused.text).targets()
                if target.startswith("/feed/")]
    assert _saved_pair(settings) is None


class _HeldCancel(FakeVideoModels):
    def __init__(self) -> None:
        super().__init__()
        self.cancel_entered, self.cancel_release = threading.Event(), threading.Event()

    def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
        self.cancel_entered.set()
        self.cancel_release.wait(JOB_WAIT_S)
        super().cancel_film(job, timeout=timeout)


def test_settings_keep_the_pair_while_a_restart_still_cancels_an_interrupted_video(
        settings, monkeypatch):
    # A pair saved first sent the restart's cancel to another caller: its GPU stayed rented.
    first = _app(settings, monkeypatch, FakeVideoModels())
    conn = first.state.context.conn
    make_ready_film(conn, _stores(settings), seconds=QUICK_SHOTS)
    group_id = conn.execute(
        "SELECT id FROM groups WHERE owner_id = 1 AND kind = 'memory'").fetchone()[0]
    insert_attempt(conn, owner_id=1, group_id=group_id, status="running",
                   decisions={"job": JOB})
    after = _HeldCancel()

    restarted = _app(settings, monkeypatch, after)
    with TestClient(restarted) as again:
        try:
            assert after.cancel_entered.wait(WAIT_S), "the restart never cancelled"
            refused = again.post(SAVE_PAIR, data=PAIR)
            kept = _saved_pair(settings)
        finally:
            after.cancel_release.set()
        saved = _wait_until(lambda: again.post(SAVE_PAIR, data=PAIR).status_code == 200,
                            timeout=WAIT_S)

    assert refused.status_code == 409, refused.status_code
    assert BEING_MADE_LINE in _refusal_text(refused)
    assert kept is None
    assert saved and _saved_pair(settings) == PAIR


def test_a_video_waiting_behind_two_films_keeps_the_pair(tmp_path, monkeypatch):
    # A video third in line was missed: Save changed the pair its anemica job still needed.
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True)
    entered, release = threading.Event(), threading.Event()

    def held_prepare(*args, **kwargs) -> None:
        entered.set()
        release.wait(JOB_WAIT_S)

    monkeypatch.setattr("web.app.build_presentation", held_prepare)
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    anna, ben, cara = (_signed_up(app, login) for login in ("guard_anna", "guard_ben",
                                                            "guard_cara"))
    for owner_id in (1, 2, 3):
        make_ready_film(app.state.context.conn, _stores(settings), owner_id=owner_id,
                        seconds=QUICK_SHOTS)
    try:
        anna.post("/feed/memory-0/prepare", data={"lang": "en"})
        assert entered.wait(WAIT_S), "anna's film Prepare never started"
        ben.post("/feed/memory-0/prepare", data={"lang": "en"})
        cara.post(MAKE_VIDEO, data={"lang": "en"})
        refused = anna.post(SAVE_PAIR, data=PAIR)
    finally:
        release.set()
        _settle(app, fake)

    assert refused.status_code == 409, refused.status_code
    assert BEING_MADE_LINE in _refusal_text(refused)
    assert _saved_pair(settings) is None
