"""Make video on the film page, the Generated videos grid and the video page (design §11.2,
§13, §13.1, §13.2). The models client is `FakeVideoModels` (tests/test_video.py), a fake at
the real `ModelsClient` contract, so the film job, the stitch and the store all run for real."""

import io
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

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
    NO_TOKEN,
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


def _page_showing(browser: TestClient, url: str, shown: Callable[[str], bool],
                  timeout: float = EVENT_WAIT_S) -> str:
    deadline = time.monotonic() + timeout
    page = browser.get(url).text
    while not shown(page) and time.monotonic() < deadline:
        time.sleep(0.05)
        page = browser.get(url).text
    return page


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


# --- TECH-276 AC2-AC8: the administrator gives the anemica caller token in the app -------

ADMIN_VIDEO = "/admin/video"
SAVE_TOKEN = "/admin/video/token"
REMOVE_TOKEN = "/admin/video/token/remove"
TOKEN = "anm-qa-caller-web-0c3a4f6e8a1d5e4f3c2b1a097b2e7d41"
TOKEN_SET_LINE = "a token is set"
REFUSED_REASON = "The video service refused this token (401)."
BUSY_LINE = "a video is being made on this device"


def _refused(status: int, detail: str) -> httpx.HTTPStatusError:
    request = httpx.Request("PUT", "http://models.invalid:9000/video/token")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    return httpx.HTTPStatusError(detail, request=request, response=response)


def test_the_administrator_saves_the_token_and_make_video_is_offered_at_once(
        settings, monkeypatch):
    unset = FakeVideoModels(spec=NO_TOKEN)
    app = _app(settings, monkeypatch, unset)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        before = browser.get(FILM_PAGE).text
        saved = browser.post(SAVE_TOKEN, data={"token": TOKEN}, follow_redirects=False)
        page = browser.get(ADMIN_VIDEO).text
        film = browser.get(FILM_PAGE).text

    assert MAKE_VIDEO not in Page(before).targets()
    assert saved.status_code == 303, saved.text
    assert unset.tokens == [TOKEN]
    assert TOKEN_SET_LINE in _text(page).lower(), _text(page)
    assert TOKEN not in page
    assert MAKE_VIDEO in Page(film).targets()


def test_a_token_the_video_service_refuses_shows_the_reason_and_offers_no_video(
        settings, monkeypatch):
    refusing = FakeVideoModels(spec=NO_TOKEN, token_error=_refused(502, REFUSED_REASON))
    app = _app(settings, monkeypatch, refusing)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        answer = browser.post(SAVE_TOKEN, data={"token": TOKEN})
        film = browser.get(FILM_PAGE).text

    assert refusing.tokens == [TOKEN]
    assert REFUSED_REASON in _text(answer.text), _text(answer.text)
    assert TOKEN not in answer.text
    assert MAKE_VIDEO not in Page(film).targets()


@pytest.fixture
def admin_app(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True)
    fake = FakeVideoModels(spec=NO_TOKEN)
    return _app(settings, monkeypatch, fake), fake


def test_the_administrator_opens_the_video_service_page_and_saves_the_token(admin_app):
    app, fake = admin_app
    admin = _signed_up(app, "video_admin")

    page = admin.get(ADMIN_VIDEO)
    saved = admin.post(SAVE_TOKEN, data={"token": TOKEN})

    assert page.status_code == 200, page.status_code
    assert saved.status_code == 303, saved.text
    assert fake.tokens == [TOKEN]


@pytest.mark.parametrize("attempt", [
    pytest.param(lambda admin, ben: ben.get(ADMIN_VIDEO), id="other-account-opens-the-page"),
    pytest.param(lambda admin, ben: ben.post(SAVE_TOKEN, data={"token": TOKEN}),
                 id="other-account-saves"),
    pytest.param(lambda admin, ben: ben.post(REMOVE_TOKEN), id="other-account-removes"),
    pytest.param(lambda admin, ben: admin.post(SAVE_TOKEN, data={"token": TOKEN},
                                               headers={"sec-fetch-site": "cross-site"}),
                 id="cross-site-save"),
    pytest.param(lambda admin, ben: admin.post(SAVE_TOKEN, data={"token": TOKEN},
                                               headers={CSRF_HEADER: ""}),
                 id="save-without-the-same-origin-marker"),
])
def test_only_the_administrator_on_its_own_site_reaches_the_token(admin_app, attempt):
    app, fake = admin_app
    admin, ben = _signed_up(app, "video_admin"), _signed_up(app, "video_ben")

    refused = attempt(admin, ben)

    assert refused.status_code == 403, refused.status_code
    assert fake.tokens == []
    assert fake.token_clears == 0


@pytest.mark.parametrize("error", [
    pytest.param(None, id="accepted"),
    pytest.param(_refused(502, REFUSED_REASON), id="refused"),
])
def test_the_token_is_in_no_page_log_line_or_database_row_of_the_app(
        settings, monkeypatch, caplog, error):
    caplog.set_level(logging.DEBUG)
    fake = FakeVideoModels(spec=NO_TOKEN, token_error=error)
    app = _app(settings, monkeypatch, fake)
    with TestClient(app) as browser:
        saved = browser.post(SAVE_TOKEN, data={"token": TOKEN})
        page = browser.get(ADMIN_VIDEO)

    dump = "\n".join(app.state.context.conn.iterdump())
    assert fake.tokens == [TOKEN]
    assert TOKEN not in saved.text
    assert TOKEN not in page.text
    assert TOKEN not in caplog.text
    assert TOKEN not in dump


@pytest.mark.parametrize("change", [
    pytest.param(lambda browser: browser.post(SAVE_TOKEN, data={"token": TOKEN},
                                              follow_redirects=False), id="save"),
    pytest.param(lambda browser: browser.post(REMOVE_TOKEN, follow_redirects=False),
                 id="remove"),
])
def test_a_token_change_while_a_video_job_runs_is_refused_and_changes_nothing(
        settings, monkeypatch, change):
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the video job never polled"
            refused = change(browser)
        finally:
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            _settle(app, held)

    assert refused.status_code == 409, refused.status_code
    assert BUSY_LINE in _text(refused.text).lower(), _text(refused.text)
    assert held.tokens == []
    assert held.token_clears == 0


def test_a_token_change_while_a_cancelled_video_still_stops_its_job_is_refused(
        settings, monkeypatch):
    # A new token would send the cancel of the old anemica job as another caller: its GPU stays rented.
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        try:
            browser.post(MAKE_VIDEO, data={"lang": "en"}, follow_redirects=False)
            assert held.entered.wait(EVENT_WAIT_S), "the video job never polled"
            browser.post(f"{MAKE_VIDEO}/cancel", data={"lang": "en"}, follow_redirects=False)
            refused = browser.post(SAVE_TOKEN, data={"token": TOKEN}, follow_redirects=False)
        finally:
            _settle(app, held)

    assert refused.status_code == 409, refused.status_code
    assert BUSY_LINE in _text(refused.text).lower(), _text(refused.text)
    assert held.tokens == []


class _HeldCancel(FakeVideoModels):
    def __init__(self) -> None:
        super().__init__()
        self.cancel_entered, self.cancel_release = threading.Event(), threading.Event()

    def cancel_film(self, job: str, *, timeout: float = 30.0) -> None:
        self.cancel_entered.set()
        self.cancel_release.wait(JOB_WAIT_S)
        super().cancel_film(job, timeout=timeout)


def test_a_token_change_while_a_restart_still_cancels_an_interrupted_video_is_refused(
        settings, monkeypatch):
    # A token saved first sent the restart's cancel as another caller: its GPU stayed rented.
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
            assert after.cancel_entered.wait(EVENT_WAIT_S), "the restart never cancelled"
            refused = again.post(SAVE_TOKEN, data={"token": TOKEN}, follow_redirects=False)
            kept = list(after.tokens)
        finally:
            after.cancel_release.set()
        saved = _wait_until(lambda: again.post(SAVE_TOKEN, data={"token": TOKEN},
                                               follow_redirects=False).status_code == 303,
                            timeout=EVENT_WAIT_S)

    assert refused.status_code == 409, refused.status_code
    assert BUSY_LINE in _text(refused.text).lower(), _text(refused.text)
    assert kept == []
    assert saved and after.tokens == [TOKEN]
    assert after.cancelled == [JOB]


def test_removing_the_token_turns_make_video_off_on_the_film_and_story_pages(
        settings, monkeypatch):
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    make_ready_film(app.state.context.conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app) as browser:
        before = browser.get(FILM_PAGE).text
        removed = browser.post(REMOVE_TOKEN, follow_redirects=False)
        film = browser.get(FILM_PAGE).text
        story = browser.get(STORY_PAGE).text

    assert MAKE_VIDEO in Page(before).targets()
    assert removed.status_code == 303, removed.text
    assert fake.token_clears == 1, fake.token_clears
    assert NOT_SET_UP_LINE in _text(film).lower(), _text(film)
    assert MAKE_VIDEO not in Page(film).targets()
    assert "no video service" in _text(story).lower(), _text(story)


# --- TECH-276 AC11-AC16: Video from a story --------------------------------------------

STORY_PAGE = "/library/videos/story"
STORY_PROGRESS = f"{STORY_PAGE}/progress"
STORY_CANCEL = f"{STORY_PAGE}/cancel"
STORY = "The girl waves at the sea\nThe dog runs to the waves"
STORY_LINES = ["The girl waves at the sea", "The dog runs to the waves"]


def _photo(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (160, 120), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _post_story(browser: TestClient, story: str, photos: Sequence[bytes], seconds: int = 1):
    return browser.post(STORY_PAGE, data={"story": story, "seconds": str(seconds)},
                        files=[("photos", (f"photo-{n}.jpg", photo, "image/jpeg"))
                               for n, photo in enumerate(photos, 1)],
                        follow_redirects=False)


def test_a_posted_story_is_one_film_job_with_line_n_for_photo_n(settings, monkeypatch):
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    with TestClient(app) as browser:
        try:
            accepted = _post_story(browser, STORY, [_photo(RED), _photo(BLUE)], seconds=2)
            started = _wait_until(lambda: bool(fake.films), timeout=EVENT_WAIT_S)
        finally:
            _settle(app, fake)

    assert accepted.status_code == 303, accepted.text
    assert started, "no film job was started"
    (sent,) = fake.films
    assert [(shot.prompt, shot.seconds) for shot in sent] == [(line, 2) for line in STORY_LINES]
    assert [close_color(mean_color(shot.image), color)
            for shot, color in zip(sent, (RED, BLUE), strict=True)] == [True, True]


@pytest.mark.parametrize(("story", "photos"), [
    pytest.param(STORY, 3, id="two-lines-three-photos"),
    pytest.param("", 1, id="empty-story"),
    pytest.param("Waves", 0, id="no-photo"),
])
def test_a_refused_story_is_a_400_spends_no_token_and_sends_nothing(
        tmp_path, monkeypatch, story, photos):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=1)
    _signed_up(app, "video_admin")
    ben = _signed_up(app, "video_ben")
    conn = app.state.context.conn
    try:
        refused = _post_story(ben, story, [_photo(RED)] * photos)
        time.sleep(SETTLE_S)
    finally:
        _settle(app, fake)

    assert refused.status_code == 400, refused.status_code
    assert _text(refused.text), refused.text
    assert fake.films == [] and fake.pictures == []
    assert tokens_left(conn, 2, settings.free_tokens) == 1
    assert conn.execute("SELECT count(*) FROM videos WHERE owner_id = 2").fetchone()[0] == 0


def test_a_story_video_lands_in_generated_videos_to_play_and_download(settings, monkeypatch):
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    conn = app.state.context.conn
    with TestClient(app) as browser:
        try:
            _post_story(browser, STORY, [_photo(RED), _photo(BLUE)], seconds=1)
            started = _wait_until(lambda: bool(fake.films), timeout=EVENT_WAIT_S)
            made = started and _wait_until(lambda: bool(_ready_video_ids(conn, 1)))
            ids = _ready_video_ids(conn, 1)
            story = _page_showing(browser, STORY_PAGE, lambda page: bool(ids) and (
                f"/video/{ids[0]}/file?download=1" in Page(page).links()))
            grid = browser.get("/library/videos").text
            download = browser.get(f"/video/{ids[0]}/file?download=1") if ids else None
        finally:
            _settle(app, fake)

    assert made, "no ready story video was saved"
    (video_id,) = ids
    assert _video_links(grid) == [video_id]
    assert f"/video/{video_id}/file?download=1" in Page(story).links()
    assert download is not None and download.status_code == 200
    assert download.headers.get("content-disposition", "").startswith("attachment")
    assert download.content[4:8] == b"ftyp"


def test_an_accepted_story_video_spends_one_token_of_a_non_administrator(
        tmp_path, monkeypatch):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=1)
    _signed_up(app, "video_admin")
    ben = _signed_up(app, "video_ben")
    conn = app.state.context.conn
    try:
        accepted = _post_story(ben, STORY, [_photo(RED), _photo(BLUE)])
        started = _wait_until(lambda: bool(fake.films), timeout=EVENT_WAIT_S)
    finally:
        _settle(app, fake)

    assert accepted.status_code == 303, accepted.text
    assert started, "ben's story video never started"
    assert len(fake.films) == 1
    assert tokens_left(conn, 2, settings.free_tokens) == 0


def test_a_story_video_with_no_token_left_is_a_402_and_sends_nothing(tmp_path, monkeypatch):
    settings, app, fake = _charged_app(tmp_path, monkeypatch, free_tokens=0)
    _signed_up(app, "video_admin")
    ben = _signed_up(app, "video_ben")
    conn = app.state.context.conn
    try:
        refused = _post_story(ben, STORY, [_photo(RED), _photo(BLUE)])
        time.sleep(SETTLE_S)
    finally:
        _settle(app, fake)

    assert refused.status_code == 402, refused.status_code
    assert NO_TOKENS in _text(refused.text), _text(refused.text)
    assert fake.films == [] and fake.pictures == []
    assert conn.execute("SELECT count(*) FROM videos WHERE owner_id = 2").fetchone()[0] == 0
    assert tokens_left(conn, 2, settings.free_tokens) == 0


def test_cancel_of_a_story_job_cancels_the_anemica_job_and_adds_no_video(
        settings, monkeypatch):
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    conn = app.state.context.conn
    with TestClient(app) as browser:
        try:
            _post_story(browser, STORY, [_photo(RED), _photo(BLUE)])
            polled = held.entered.wait(EVENT_WAIT_S)
            progress = browser.get(STORY_PROGRESS).text
            browser.post(STORY_CANCEL, follow_redirects=False)
            held.release.set()
            cancelled = _wait_until(lambda: JOB in held.cancelled, timeout=EVENT_WAIT_S)
        finally:
            _settle(app, held)

    assert polled, "the story job never polled"
    assert STAGE_NAMES.search(visible_text(progress)), progress
    assert re.search(r"\b\d{1,3}%", visible_text(progress)), progress
    assert STORY_CANCEL in Page(progress).targets()
    assert cancelled, held.cancelled
    assert _ready_video_ids(conn, 1) == []


def test_an_app_restart_cancels_the_job_of_a_running_story_video_and_says_interrupted(
        settings, monkeypatch):
    first = _app(settings, monkeypatch, FakeVideoModels())
    insert_attempt(first.state.context.conn, owner_id=1, group_id=None, status="running",
                   decisions={"job": JOB})
    after = FakeVideoModels()

    restarted = _app(settings, monkeypatch, after)
    with TestClient(restarted) as again:
        cancelled = _wait_until(lambda: JOB in after.cancelled, timeout=EVENT_WAIT_S)
        story = again.get(STORY_PAGE).text

    assert cancelled, after.cancelled
    assert "interrupted" in _text(story).lower(), _text(story)


def test_a_failed_story_video_shows_the_video_service_reason_and_adds_no_video(
        settings, monkeypatch):
    failing = FakeVideoModels(statuses=(job_status("failed", "finished", 0, error=FilmError(
        code="time_cap_reached", message="QA-STORY-CAP")),))
    app = _app(settings, monkeypatch, failing)
    conn = app.state.context.conn
    with TestClient(app) as browser:
        try:
            _post_story(browser, STORY, [_photo(RED), _photo(BLUE)])
            failed = _wait_until(lambda: conn.execute(
                "SELECT count(*) FROM videos WHERE status = 'failed'").fetchone()[0] == 1,
                timeout=EVENT_WAIT_S)
            page = _text(_page_showing(browser, STORY_PAGE,
                                       lambda page: failed and "QA-STORY-CAP" in _text(page)))
        finally:
            _settle(app, failing)

    assert failed, "the story job was not stored as failed"
    assert "time_cap_reached" in page, page
    assert "QA-STORY-CAP" in page, page
    assert _ready_video_ids(conn, 1) == []


def test_deleting_a_memory_leaves_the_running_story_video_alone(settings, monkeypatch):
    # Regression: a story key names no memory, so a memory delete cancelled the story job.
    held = FakeVideoModels(hold_first=True)
    app = _app(settings, monkeypatch, held)
    conn = app.state.context.conn
    make_ready_film(conn, _stores(settings), seconds=QUICK_SHOTS)
    with TestClient(app, follow_redirects=False) as browser:
        try:
            _post_story(browser, STORY, [_photo(RED), _photo(BLUE)])
            assert held.entered.wait(EVENT_WAIT_S), "the story job never polled"
            deleted = browser.post(f"/organize/memories/{_film_group(browser)}/delete")
            held.release.set()
            made = _wait_until(lambda: bool(_ready_video_ids(conn, 1)))
        finally:
            _settle(app, held)

    assert deleted.status_code == 303, deleted.status_code
    assert made, "the story video was cancelled by the memory delete"
    assert JOB not in held.cancelled


# --- TECH-276: the story and the token in the one job line (§3.2, §11.2) ----------------

PREPARE = f"/feed/{MEMORY}/prepare"
STORY_PHOTO_LIMIT = 50 * 1024 * 1024


class _HeldFilm:
    """`build_presentation` of a film Prepare: holds the first film until `release` is
    set and records each film's account and whether it was cancelled when it ended."""

    def __init__(self) -> None:
        self.ended: list[tuple[int, bool]] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, conn, client, audio, owner_id, group_id, *, language, cancelled, **kw):
        with self._lock:
            first = not self.entered.is_set()
            self.entered.set()
        if first:
            self.release.wait(JOB_WAIT_S)
        with self._lock:
            self.ended.append((owner_id, cancelled()))


@pytest.fixture
def film_line(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
                        models_base_url="http://models.invalid:9000", require_login=True)
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    film = _HeldFilm()
    monkeypatch.setattr("web.app.build_presentation", film)
    anna, ben, cleo = (_signed_up(app, login) for login in ("line_anna", "line_ben",
                                                            "line_cleo"))
    conn = app.state.context.conn
    for owner_id in (1, 2, 3):
        make_ready_film(conn, _stores(settings), owner_id=owner_id, seconds=QUICK_SHOTS)
    yield SimpleNamespace(app=app, conn=conn, fake=fake, film=film, anna=anna, ben=ben,
                          cleo=cleo)
    film.release.set()
    _settle(app, fake)


def _anna_film_runs(line) -> None:
    line.anna.post(PREPARE, data={"lang": "en"})
    assert line.film.entered.wait(EVENT_WAIT_S), "anna's film never started"


def test_a_story_of_another_account_waits_behind_the_running_film_and_never_cancels_it(
        film_line):
    _anna_film_runs(film_line)
    accepted = _post_story(film_line.ben, STORY, [_photo(RED), _photo(BLUE)])
    waiting = _text(film_line.ben.get(STORY_PROGRESS).text).lower()
    sent_while_the_film_runs = list(film_line.fake.films)
    film_line.film.release.set()
    made = _wait_until(lambda: bool(_ready_video_ids(film_line.conn, 2)))

    assert accepted.status_code == 303, accepted.text
    assert sent_while_the_film_runs == []
    assert "waiting for" in waiting, waiting
    assert made, "ben's story video was never made"
    assert film_line.film.ended == [(1, False)]


@pytest.mark.parametrize("wait", [
    pytest.param(lambda line: _post_story(line.ben, STORY, [_photo(RED), _photo(BLUE)]),
                 id="story-next-in-line"),
    pytest.param(lambda line: (line.ben.post(PREPARE, data={"lang": "en"}),
                               line.cleo.post(MAKE_VIDEO, data={"lang": "en"})),
                 id="video-waiting-behind-a-film"),
])
def test_a_token_change_while_a_video_or_story_job_waits_is_refused_and_changes_nothing(
        film_line, wait):
    _anna_film_runs(film_line)
    wait(film_line)
    refused = film_line.anna.post(SAVE_TOKEN, data={"token": TOKEN})

    assert refused.status_code == 409, refused.status_code
    assert BUSY_LINE in _text(refused.text).lower(), _text(refused.text)
    assert film_line.fake.tokens == []


def test_a_token_change_is_taken_once_a_waiting_video_left_with_its_memory(film_line):
    # Regression: a deleted memory's waiting video kept blocking every token change.
    _anna_film_runs(film_line)
    film_line.ben.post(PREPARE, data={"lang": "en"})
    film_line.cleo.post(MAKE_VIDEO, data={"lang": "en"})
    cleo_memory = film_line.conn.execute(
        "SELECT id FROM groups WHERE owner_id = 3 AND kind = 'memory'").fetchone()[0]
    deleted = film_line.cleo.post(f"/organize/memories/{cleo_memory}/delete")
    saved = film_line.anna.post(SAVE_TOKEN, data={"token": TOKEN})

    assert deleted.status_code == 303, deleted.status_code
    assert saved.status_code == 303, saved.text
    assert film_line.fake.tokens == [TOKEN]


def test_a_story_refused_for_its_photo_count_reads_no_photo(settings, monkeypatch):
    # Regression: every upload was read, up to 50 MB each, before the story was checked.
    fake = FakeVideoModels()
    app = _app(settings, monkeypatch, fake)
    with TestClient(app) as browser:
        refused = _post_story(browser, STORY, [b"\0" * (STORY_PHOTO_LIMIT + 1),
                                               _photo(RED), _photo(BLUE)])

    page = _text(refused.text)
    assert refused.status_code == 400, refused.status_code
    assert "2 lines and there are 3 photos" in page, page
    assert "larger than" not in page, page
    assert fake.films == []
