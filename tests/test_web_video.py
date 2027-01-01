"""Make video on the film page, the Generated videos grid and the video page (design §11.2,
§13, §13.1, §13.2). The models client is `FakeVideoModels` (tests/test_video.py), a fake at
the real `ModelsClient` contract, so the film job, the stitch and the store all run for real."""

import json
import re
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from accounts.store import csrf_token, tokens_left
from albums.memory_store import Memory, replace_memories
from config import Settings
from feed import video as video_module
from feed.video import VideoStorage
from inference.models_client import FilmError, VideoSpec
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.pages import Page, has_cyrillic, main, store_language, visible_text
from tests.sessions import sign_up
from tests.test_video import (
    JOB,
    FakeVideoModels,
    close_color,
    insert_attempt,
    insert_ready_video,
    job_status,
    make_ready_film,
    mean_color,
)
from web.accounts_api import CSRF_HEADER, NO_TOKENS, SESSION_COOKIE
from web.app import create_app

MEMORY = "memory-0"
FILM_PAGE = f"/feed/{MEMORY}?lang=en"
MAKE_VIDEO = f"/feed/{MEMORY}/video"
JOB_WAIT_S = 45.0
EVENT_WAIT_S = 10.0
QUICK_SHOTS = (1.0, 1.0)
PASSWORD = "pass8chr"
VIDEO_TITLE = "Harbour morning, generated"
STAGE_NAMES = re.compile(
    r"reading the film|writing the camera directions|waiting for a GPU|renting a GPU"
    r"|starting the video model|animating|returning the GPU|fetching the clips"
    r"|joining the shots|adding the voice and music|saving the video")
GENERATED_BADGE = re.compile(r"\bGenerated\b(?! videos)")
VIDEO_LINK = re.compile(r"/video/(\d+)\?ctx=videos")
RED = (200, 30, 30)
BLUE = (30, 30, 200)
OTHER_JOB = "9b2e7d41-0c3a-4f6e-8a1d-5e4f3c2b1a09"
NOT_SET_UP = VideoSpec(offered=False, model=None,
                       reason="the video service is not set up on this device")
NOT_SET_UP_LINE = "no video service set up"
NOT_SET_UP_LINE_RU = "не настроен сервис видео"
SETTLE_S = 0.3


def _stores(settings: Settings) -> VideoStorage:
    return VideoStorage(audio=LocalStorage(settings.audio_dir),
                        originals=LocalStorage(settings.originals_dir),
                        derived=LocalStorage(settings.thumb_dir),
                        videos=LocalStorage(settings.videos_dir))


def _wait_until(check: Callable[[], bool], timeout: float = JOB_WAIT_S) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def _video_links(body: str) -> list[int]:
    return [int(found.group(1)) for href in Page(body).links()
            if (found := VIDEO_LINK.fullmatch(href))]


def _played(body: str) -> set[str]:
    return {e.attrs["src"] for e in Page(body).elements
            if e.tag in ("video", "source") and "src" in e.attrs}


def _ready_video_ids(conn, owner_id: int) -> list[int]:
    return [row[0] for row in conn.execute(
        "SELECT id FROM videos WHERE owner_id = ? AND status = 'ready'", (owner_id,))]


def _settle(app, fake: FakeVideoModels) -> None:
    """Let a job this test started end before its data folder goes away. A video job
    runs in the one film slot (D6), so a free slot means no job runs."""
    fake.release.set()
    _wait_until(lambda: not getattr(app.state, "feed_slot_busy", False), timeout=JOB_WAIT_S)


def _app(settings: Settings, monkeypatch, fake: FakeVideoModels):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: fake)
    return create_app(settings)


def _text(html: str) -> str:
    return " ".join(visible_text(html).split())


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(video_module, "POLL_SECONDS", 0.0, raising=False)


@pytest.fixture
def fake() -> FakeVideoModels:
    return FakeVideoModels()


@pytest.fixture
def client(settings, monkeypatch, fake):
    app = _app(settings, monkeypatch, fake)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as test_client:
        yield test_client
        _settle(app, fake)


def _film_group(client) -> int:
    return client.app.state.context.conn.execute(
        "SELECT id FROM groups WHERE owner_id = 1 AND kind = 'memory'").fetchone()[0]


def _video(client, settings, *, title: str = VIDEO_TITLE, created_at: str = "2026-01-01T00:00:00",
           owner_id: int = 1) -> int:
    return insert_ready_video(client.app.state.context.conn, LocalStorage(settings.videos_dir),
                              owner_id=owner_id, group_id=_film_group(client), title=title,
                              created_at=created_at)


def test_a_ready_film_offers_make_video(client):
    body = client.get(FILM_PAGE).text

    assert MAKE_VIDEO in Page(body).targets()
    assert "Make video" in visible_text(body)


def test_make_video_runs_a_job_with_a_named_stage_a_percentage_and_cancel(
        settings, monkeypatch):
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the job never asked for a clip"

            progress = browser.get(f"{MAKE_VIDEO}/progress?lang=en").text
        finally:
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            _settle(app, held)

    assert STAGE_NAMES.search(visible_text(progress)), progress
    assert re.search(r"\b\d{1,3}%", visible_text(progress)), progress
    assert f"{MAKE_VIDEO}/cancel" in Page(progress).targets()


def test_make_video_on_an_unknown_memory_is_404(client):
    response = client.post("/feed/memory-9/video", data={"lang": "en"}, follow_redirects=False)

    assert response.status_code == 404


def test_make_video_saves_the_video_to_generated_videos_with_no_other_step(client):
    conn = client.app.state.context.conn

    client.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
    finished = _wait_until(lambda: bool(_ready_video_ids(conn, 1)))

    assert finished, "no ready video was saved"
    (video_id,) = _ready_video_ids(conn, 1)
    grid = client.get("/library/videos").text
    assert _video_links(grid) == [video_id]
    assert "Harbour morning" in visible_text(grid)
    played = client.get(f"/video/{video_id}/file")
    assert played.status_code == 200
    assert played.content[4:8] == b"ftyp"


def test_the_grid_shows_the_poster_title_language_and_length(client, settings):
    video_id = _video(client, settings)

    response = client.get("/library/videos")

    assert response.status_code == 200
    grid = main(response.text)
    assert _video_links(grid) == [video_id]
    assert f"/video/{video_id}/poster" in {e.attrs.get("src") for e in Page(grid).find_all("img")}
    text = visible_text(grid)
    assert VIDEO_TITLE in text
    assert "English" in text
    assert "0:42" in text
    assert "/library/videos" in Page(client.get("/library").text).links()


def test_the_video_page_plays_the_file_and_offers_download(client, settings):
    video_id = _video(client, settings)

    response = client.get(f"/video/{video_id}?ctx=videos")

    assert response.status_code == 200
    page = response.text
    assert f"/video/{video_id}/file" in _played(page)
    assert f"/video/{video_id}/file?download=1" in Page(page).links()


def test_the_file_serves_byte_ranges_and_downloads_as_an_attachment(client, settings):
    video_id = _video(client, settings)
    stored = LocalStorage(settings.videos_dir).read(f"qa-video-{video_id}.mp4")

    ranged = client.get(f"/video/{video_id}/file", headers={"Range": "bytes=0-9"})
    download = client.get(f"/video/{video_id}/file?download=1")

    assert ranged.status_code == 206
    assert ranged.content == stored[:10]
    assert ranged.headers["content-type"].startswith("video/mp4")
    assert download.status_code == 200
    assert download.content == stored
    assert download.headers.get("content-disposition", "").startswith("attachment")


def test_a_video_still_plays_after_the_app_restarts(client, settings, monkeypatch, fake):
    video_id = _video(client, settings)

    restarted = _app(settings, monkeypatch, fake)
    with TestClient(restarted) as again:
        page = again.get(f"/video/{video_id}?ctx=videos")
        played = again.get(f"/video/{video_id}/file")

    assert page.status_code == 200
    assert f"/video/{video_id}/file" in _played(page.text)
    assert played.status_code == 200
    assert played.content[4:8] == b"ftyp"


def test_an_unknown_video_is_404(client):
    assert client.get("/video/999999?ctx=videos").status_code == 404
    assert client.get("/video/999999/file").status_code == 404


def test_the_tile_and_the_page_show_the_generated_badge(client, settings):
    video_id = _video(client, settings)

    grid = client.get("/library/videos").text
    page = client.get(f"/video/{video_id}?ctx=videos").text

    assert _video_links(grid) == [video_id]
    assert GENERATED_BADGE.search(visible_text(main(grid))), visible_text(main(grid))
    assert f"/video/{video_id}/file" in _played(page)
    assert GENERATED_BADGE.search(visible_text(main(page))), visible_text(main(page))


def test_the_film_page_shows_why_the_last_video_failed(client):
    insert_attempt(client.app.state.context.conn, owner_id=1, group_id=_film_group(client),
                   status="failed", error="the clip call failed: QA-REASON-7")

    body = client.get(FILM_PAGE).text

    assert "QA-REASON-7" in visible_text(body)


def test_the_film_page_shows_a_job_stopped_by_a_restart_as_interrupted(client):
    insert_attempt(client.app.state.context.conn, owner_id=1, group_id=_film_group(client),
                   status="running")

    body = client.get(FILM_PAGE).text

    assert "interrupted" in visible_text(body).lower()


# --- TECH-186 AC6: Make video is offered only where the video service is set up ------


def _profile_settings(tmp_path, profile: str) -> Settings:
    return Settings(data_dir=tmp_path, profile=profile, use_fake_embedder=True,
                    use_fake_inference=True, models_base_url="http://models.invalid:9000",
                    require_login=False)


@pytest.mark.parametrize("profile", ["mac", "jetson", "cloud"])
def test_without_the_video_service_the_film_page_says_it_is_not_set_up_and_refuses(
        tmp_path, monkeypatch, profile):
    unset = FakeVideoModels(spec=NOT_SET_UP)
    app = _app(_profile_settings(tmp_path, profile), monkeypatch, unset)
    make_ready_film(app.state.context.conn, _stores(app.state.context.settings),
                    seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        page = browser.get(FILM_PAGE).text
        refused = browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)

    assert NOT_SET_UP_LINE in _text(page).lower(), _text(page)
    assert MAKE_VIDEO not in Page(page).targets()
    assert 400 <= refused.status_code < 600, refused.status_code
    assert NOT_SET_UP_LINE in _text(refused.text).lower(), refused.text
    assert unset.films == [] and unset.pictures == []


def test_without_the_video_service_the_russian_film_page_says_it_is_not_set_up(
        settings, monkeypatch):
    app = _app(settings, monkeypatch, FakeVideoModels(spec=NOT_SET_UP))
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        store_language(browser, "ru")
        page = browser.get(FILM_PAGE).text

    assert NOT_SET_UP_LINE_RU in _text(page), _text(page)
    assert MAKE_VIDEO not in Page(page).targets()


def test_the_jetson_film_page_offers_make_video_when_the_video_service_is_set_up(
        tmp_path, monkeypatch):
    app = _app(_profile_settings(tmp_path, "jetson"), monkeypatch, FakeVideoModels())
    make_ready_film(app.state.context.conn, _stores(app.state.context.settings),
                    seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        page = browser.get(FILM_PAGE).text

    assert MAKE_VIDEO in Page(page).targets()
    assert "Make video" in visible_text(page)


# --- TECH-216: the film page names the missing part; no change under a running video ----

PAIR_URL = "https://anemica-settings-qa.example.invalid"
CALLER_TOKEN = "ak_live_qa_settings_caller_token_7Qf29xK4"
PAIR = {"url": PAIR_URL, "token": CALLER_TOKEN}
NO_PAIR = VideoSpec(offered=False, model=None,
                    reason="the anemica address and caller token are not set",
                    missing="address_and_token")
NO_CLIP_STORE = VideoSpec(offered=False, model=None,
                          reason="the clip store is not set up in the models service environment",
                          missing="clip_store")
NO_PAIR_LINES = ("anemica address and caller token", "administrator enters them in settings")
NO_CLIP_STORE_LINES = ("clip store",)
RUSSIAN_ANEMICA_SENTENCE = re.compile(r"[А-Яа-яЁё][^.]*anemica|anemica[^.]*[А-Яа-яЁё]")
BEING_MADE_LINE = "a video is being made"
SAVE_PAIR = "/settings/video"
CLEAR_PAIR = "/settings/video/clear"


def _saved_pair(settings: Settings) -> dict | None:
    path = settings.video_service_path
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {key: stored.get(key) for key in PAIR}


@pytest.mark.parametrize(("spec", "lines"), [
    pytest.param(NO_PAIR, NO_PAIR_LINES, id="no-address-and-token"),
    pytest.param(NO_CLIP_STORE, NO_CLIP_STORE_LINES, id="no-clip-store"),
])
def test_the_film_page_names_the_missing_part_and_offers_no_make_video(
        settings, monkeypatch, spec, lines):
    app = _app(settings, monkeypatch, FakeVideoModels(spec=spec))
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        page = browser.get(FILM_PAGE).text

    text = _text(page).lower()
    assert all(line in text for line in lines), text
    assert MAKE_VIDEO not in Page(page).targets()


@pytest.mark.parametrize(("spec", "lines"), [
    pytest.param(NO_PAIR, NO_PAIR_LINES, id="no-address-and-token"),
    pytest.param(NO_CLIP_STORE, NO_CLIP_STORE_LINES, id="no-clip-store"),
])
def test_a_direct_make_video_without_the_missing_part_is_a_409_that_names_it(
        settings, monkeypatch, spec, lines):
    unset = FakeVideoModels(spec=spec)
    app = _app(settings, monkeypatch, unset)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        refused = browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)

    assert refused.status_code == 409, refused.status_code
    text = _text(refused.text).lower()
    assert all(line in text for line in lines), text
    assert unset.films == [] and unset.pictures == []


def test_the_russian_film_page_names_the_missing_address_and_token(settings, monkeypatch):
    app = _app(settings, monkeypatch, FakeVideoModels(spec=NO_PAIR))
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        store_language(browser, "ru")
        page = browser.get(FILM_PAGE).text

    text = _text(page)
    assert NOT_SET_UP_LINE_RU not in text, text
    assert not any(line in text.lower() for line in NO_PAIR_LINES), text
    assert RUSSIAN_ANEMICA_SENTENCE.search(text), text
    assert MAKE_VIDEO not in Page(page).targets()


@pytest.mark.parametrize(("route", "form", "before"), [
    pytest.param(SAVE_PAIR, PAIR, None, id="save"),
    pytest.param(CLEAR_PAIR, {}, PAIR, id="clear"),
])
def test_settings_refuse_to_change_the_pair_while_a_video_is_made(
        settings, monkeypatch, route, form, before):
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    if before is not None:
        settings.video_service_path.write_text(json.dumps(before), encoding="utf-8")
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the job never polled its film job"
            refused = browser.post(route, data=form)
        finally:
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            _settle(app, held)

    assert refused.status_code == 409, refused.status_code
    assert BEING_MADE_LINE in _text(refused.text).lower(), _text(refused.text)
    assert f"/feed/{MEMORY}" in {
        target.partition("?")[0] for target in Page(refused.text).targets()}
    assert _saved_pair(settings) == before


def test_settings_refuse_to_change_the_pair_while_a_cancelled_video_still_stops_its_job(
        settings, monkeypatch):
    # A new pair would send the cancel of the old anemica job to another caller: its GPU stays rented.
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the job never polled its film job"
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            refused = browser.post(SAVE_PAIR, data=PAIR)
        finally:
            _settle(app, held)

    assert refused.status_code == 409, refused.status_code
    assert BEING_MADE_LINE in _text(refused.text).lower(), _text(refused.text)
    assert _saved_pair(settings) is None


@pytest.mark.parametrize(("video_waits", "status", "saved"), [
    pytest.param(False, 200, PAIR, id="prepare-alone"),
    pytest.param(True, 409, None, id="video-waits-behind-prepare"),
])
def test_a_film_prepare_lets_settings_change_the_pair_but_a_video_waiting_behind_it_does_not(
        settings, monkeypatch, video_waits, status, saved):
    import threading

    entered, release = threading.Event(), threading.Event()

    def held_prepare(*args, **kwargs) -> None:
        entered.set()
        release.wait(JOB_WAIT_S)

    monkeypatch.setattr("web.app.build_presentation", held_prepare)
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"}, follow_redirects=False)
            assert entered.wait(EVENT_WAIT_S), "the film Prepare never started"
            if video_waits:
                browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            answer = browser.post(SAVE_PAIR, data=PAIR)
        finally:
            release.set()
            _settle(app, fake)

    assert answer.status_code == status, answer.status_code
    assert _saved_pair(settings) == saved
    assert (f"/feed/{MEMORY}" in {
        target.partition("?")[0] for target in Page(answer.text).targets()}) == video_waits


def test_settings_save_the_pair_once_the_video_has_ended(client, settings):
    conn = client.app.state.context.conn
    client.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
    ended = _wait_until(lambda: bool(_ready_video_ids(conn, 1))
                        and not getattr(client.app.state, "feed_slot_busy", False))

    saved = client.post(SAVE_PAIR, data=PAIR)

    assert ended, "the video never ended"
    assert saved.status_code == 200, saved.status_code
    assert _saved_pair(settings) == PAIR


# --- TECH-186 AC2: the stages of the film job in Russian -----------------------------


def test_the_russian_progress_names_the_gpu_rent_stage(settings, monkeypatch):
    held = FakeVideoModels(statuses=(job_status("running", "renting_gpu", 0),), hold_poll=1)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        store_language(browser, "ru")
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the job never polled its stage twice"
            progress = _text(browser.get(f"{MAKE_VIDEO}/progress?lang=en").text)
        finally:
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            _settle(app, held)

    stage, _, percent = progress.partition("·")
    assert re.search(r"\b\d{1,3}%", percent), progress
    assert "renting a GPU" not in progress, progress
    assert has_cyrillic(stage), progress


# --- TECH-186 AC4: the film page shows the video service's failure ------------------


def test_a_failed_film_job_shows_the_video_service_reason_on_the_film_page(
        settings, monkeypatch):
    failing = FakeVideoModels(statuses=(job_status("failed", "finished", 0, error=FilmError(
        code="time_cap_reached", message="QA-CAP-ON-PAGE")),))
    app = _app(settings, monkeypatch, failing)
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            failed = _wait_until(lambda: conn.execute(
                "SELECT count(*) FROM videos WHERE status = 'failed'").fetchone()[0] == 1,
                timeout=EVENT_WAIT_S)
            page = _text(browser.get(FILM_PAGE).text)
        finally:
            _settle(app, failing)

    assert failed, "the film job was not stored as failed"
    assert "video service" in page.lower(), page
    assert "time_cap_reached" in page, page
    assert "QA-CAP-ON-PAGE" in page, page


# --- TECH-186 AC8: an app restart cancels the job of an interrupted attempt -----------


def test_an_app_restart_cancels_the_video_job_of_an_interrupted_attempt(
        client, settings, monkeypatch):
    insert_attempt(client.app.state.context.conn, owner_id=1, group_id=_film_group(client),
                   status="running", decisions={"job": JOB})
    after = FakeVideoModels()

    restarted = _app(settings, monkeypatch, after)
    with TestClient(restarted) as again:
        cancelled = _wait_until(lambda: JOB in after.cancelled, timeout=EVENT_WAIT_S)
        body = again.get(FILM_PAGE).text

    assert cancelled, after.cancelled
    assert after.cancelled == [JOB]
    assert "interrupted" in visible_text(body).lower()


def test_an_app_restart_cancels_only_running_attempts_that_hold_a_job(
        client, settings, monkeypatch):
    conn, group_id = client.app.state.context.conn, _film_group(client)
    insert_attempt(conn, owner_id=1, group_id=group_id, status="running", language="ru")
    insert_attempt(conn, owner_id=1, group_id=group_id, status="failed", error="QA failed",
                   decisions={"job": OTHER_JOB})
    insert_attempt(conn, owner_id=1, group_id=group_id, status="running",
                   decisions={"job": JOB})
    after = FakeVideoModels()

    restarted = _app(settings, monkeypatch, after)
    with TestClient(restarted):
        cancelled = _wait_until(lambda: JOB in after.cancelled, timeout=EVENT_WAIT_S)
        time.sleep(SETTLE_S)

    assert cancelled, after.cancelled
    assert after.cancelled == [JOB]


# --- AC9, AC11: accounts ----------------------------------------------------------------


@pytest.fixture
def accounts_app(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True)
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    return settings, app, held


def _signed_up(app, login: str) -> TestClient:
    browser = TestClient(app, follow_redirects=False)
    assert sign_up(browser, login, PASSWORD).status_code == 303
    browser.headers[CSRF_HEADER] = csrf_token(browser.cookies[SESSION_COOKIE])
    return browser


def test_a_second_account_waits_for_the_running_video_and_never_cancels_it(accounts_app):
    settings, app, held = accounts_app
    anna, ben = _signed_up(app, "video_anna"), _signed_up(app, "video_ben")
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), owner_id=1, seconds=QUICK_SHOTS, colors=(RED, RED))
    make_ready_film(conn, _stores(settings), owner_id=2, seconds=QUICK_SHOTS,
                    colors=(BLUE, BLUE))
    def colors() -> list[str]:
        return ["anna" if close_color(mean_color(image), RED)
                else "ben" if close_color(mean_color(image), BLUE) else "other"
                for image in held.pictures]

    try:
        anna.post(MAKE_VIDEO, data={"lang": "en"})
        assert held.entered.wait(EVENT_WAIT_S), "anna's job never asked for a clip"
        ben.post(MAKE_VIDEO, data={"lang": "en"})
        while_anna_runs = colors()
        held.release.set()
        done = _wait_until(lambda: "ben" in colors() and bool(_ready_video_ids(conn, 1)))
    finally:
        _settle(app, held)

    assert while_anna_runs and set(while_anna_runs) == {"anna"}
    assert done, colors()
    seen = colors()
    first_ben = seen.index("ben")
    assert seen[:first_ben] and all(who == "anna" for who in seen[:first_ben])
    assert len(_ready_video_ids(conn, 1)) == 1


def test_cancel_from_another_account_leaves_the_running_video_alone(accounts_app):
    settings, app, held = accounts_app
    anna, ben = _signed_up(app, "video_anna"), _signed_up(app, "video_ben")
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), owner_id=1, seconds=QUICK_SHOTS)
    make_ready_film(conn, _stores(settings), owner_id=2, seconds=QUICK_SHOTS)
    try:
        anna.post(MAKE_VIDEO, data={"lang": "en"})
        assert held.entered.wait(EVENT_WAIT_S), "anna's job never asked for a clip"
        ben.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"})
        held.release.set()
        finished = _wait_until(lambda: bool(_ready_video_ids(conn, 1)))
    finally:
        _settle(app, held)

    assert finished, "anna's video was cancelled by another account"
    assert _ready_video_ids(conn, 2) == []


# --- B1: Make video costs a non-administrator one free token (design §3.2, §11.2) ---------


def _charged_app(tmp_path, monkeypatch, free_tokens: int):
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True,
                        free_tokens=free_tokens)
    fake = FakeVideoModels()
    return settings, _app(settings, monkeypatch, fake), fake


def test_an_accepted_make_video_spends_one_token_of_a_non_administrator(tmp_path, monkeypatch):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=3)
    _signed_up(app, "video_admin")
    ben = _signed_up(app, "video_ben")
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), owner_id=2, seconds=QUICK_SHOTS)
    try:
        accepted = ben.post(MAKE_VIDEO, data={"lang": "en"})
        made = _wait_until(lambda: bool(_ready_video_ids(conn, 2)))
    finally:
        _settle(app, fake)

    assert accepted.status_code == 303, accepted.text
    assert made, "ben's video was never made"
    assert len(fake.films) == 1
    assert tokens_left(conn, 2, settings.free_tokens) == 2


def test_make_video_with_no_token_left_is_a_402_and_sends_nothing_to_the_video_service(
        tmp_path, monkeypatch):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=0)
    _signed_up(app, "video_admin")
    ben = _signed_up(app, "video_ben")
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), owner_id=2, seconds=QUICK_SHOTS)
    try:
        refused = ben.post(MAKE_VIDEO, data={"lang": "en"})
        time.sleep(SETTLE_S)
    finally:
        _settle(app, fake)

    assert refused.status_code == 402, refused.status_code
    assert NO_TOKENS in _text(refused.text), _text(refused.text)
    assert fake.films == [] and fake.pictures == []
    assert conn.execute("SELECT count(*) FROM videos WHERE owner_id = 2").fetchone()[0] == 0
    assert tokens_left(conn, 2, settings.free_tokens) == 0


def test_the_administrator_spends_no_token_on_make_video(tmp_path, monkeypatch):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=0)
    admin = _signed_up(app, "video_admin")
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), owner_id=1, seconds=QUICK_SHOTS)
    try:
        accepted = admin.post(MAKE_VIDEO, data={"lang": "en"})
        made = _wait_until(lambda: bool(_ready_video_ids(conn, 1)))
    finally:
        _settle(app, fake)

    assert accepted.status_code == 303, accepted.text
    assert made, "the administrator's video was never made"
    assert conn.execute("SELECT tokens_spent FROM accounts WHERE id = 1").fetchone()[0] == 0


def test_another_account_gets_404_for_a_video_and_does_not_see_it(accounts_app):
    settings, app, _ = accounts_app
    anna, ben = _signed_up(app, "video_anna"), _signed_up(app, "video_ben")
    conn = app.state.context.conn
    film = make_ready_film(conn, _stores(settings), owner_id=1, seconds=QUICK_SHOTS)
    video_id = insert_ready_video(conn, LocalStorage(settings.videos_dir), owner_id=1,
                                  group_id=film.group_id, title=VIDEO_TITLE)
    assert anna.get(f"/video/{video_id}?ctx=videos").status_code == 200

    assert ben.get(f"/video/{video_id}?ctx=videos").status_code == 404
    assert ben.get(f"/video/{video_id}/file").status_code == 404
    ben_grid = ben.get("/library/videos")
    assert ben_grid.status_code == 200
    assert not any(f"/video/{video_id}" in target for target in Page(ben_grid.text).targets())


def _three_videos(client, settings) -> tuple[int, int, int]:
    oldest = _video(client, settings, title="first", created_at="2026-01-01T00:00:00")
    middle = _video(client, settings, title="second", created_at="2026-01-02T00:00:00")
    newest = _video(client, settings, title="third", created_at="2026-01-03T00:00:00")
    return oldest, middle, newest


def test_the_grid_opens_each_video_with_ctx_videos(client, settings):
    oldest, middle, newest = _three_videos(client, settings)

    grid = client.get("/library/videos").text

    linked = list(dict.fromkeys(_video_links(grid)))
    assert linked == [newest, middle, oldest]


def test_prev_and_next_stay_inside_the_grid(client, settings):
    oldest, middle, newest = _three_videos(client, settings)

    page = client.get(f"/video/{middle}?ctx=videos").text

    assert set(_video_links(page)) - {middle} == {newest, oldest}
    assert "/library/videos" in Page(page).links()


def test_the_newest_video_has_only_a_next_neighbour(client, settings):
    _, middle, newest = _three_videos(client, settings)

    page = client.get(f"/video/{newest}?ctx=videos").text

    assert f"/video/{newest}/file" in _played(page)
    assert set(_video_links(page)) - {newest} == {middle}


def test_the_new_video_texts_are_shown_in_russian(client, settings):
    video_id = _video(client, settings)
    store_language(client, "ru")

    film = client.get(FILM_PAGE).text
    grid = client.get("/library/videos").text
    page = client.get(f"/video/{video_id}?ctx=videos").text

    assert MAKE_VIDEO in Page(film).targets()
    assert "Make video" not in visible_text(film)
    assert _video_links(grid) == [video_id]
    assert "Generated" not in visible_text(main(grid))
    assert f"/video/{video_id}/file" in _played(page)
    page_text = visible_text(main(page))
    assert "Download" not in page_text
    assert "Generated" not in page_text


OWNER = 1
TITLE = "Harbour morning"
def _library(conn) -> int:
    ids = [add_photo(conn, owner_id=OWNER, content_hash=f"iso{n}", thumb_key=f"iso{n}.jpg",
                     ai_title=f"pier {n}", caption=f"pier {n}", width=640, height=480,
                     shot_at=f"2025-07-1{n}T10:00:00")
           for n in range(3)]
    replace_memories(conn, OWNER, [Memory(TITLE, "A morning.", ids, "sig")])
    conn.commit()
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()[0]


@pytest.fixture
def library_client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_a_video_is_in_the_generated_videos_grid_and_not_in_the_photo_grid(
        library_client, settings):
    client = library_client
    conn = client.app.state.context.conn
    group_id = _library(conn)
    video_id = insert_ready_video(conn, LocalStorage(settings.videos_dir), owner_id=OWNER,
                                  group_id=group_id, title="Only in the video grid")

    videos_grid = client.get("/library/videos")
    photo_grid = client.get("/library")

    assert videos_grid.status_code == 200
    assert _video_links(videos_grid.text) == [video_id]
    assert photo_grid.status_code == 200
    assert not any(f"/video/{video_id}" in target for target in Page(photo_grid.text).targets())
    assert "Only in the video grid" not in visible_text(photo_grid.text)
