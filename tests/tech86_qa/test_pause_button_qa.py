"""TECH-86 AC4 (review B1): the "❚❚ Pause" button of a ready film. The style tests resolve
the served `feed.css` against the served ready page, as `tests/test_feed_controls_hide_qa.py`
does for the rest of the action row; the player tests run the real `feed-gl.js` under node
with the same harness and a `#pause` element (design §11.1 Controls)."""

import json
import re
import subprocess

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from db.settings import set_setting
from tests.factories import add_photo
from tests.test_feed_controls_hide_qa import (
    EXPORTING,
    FILM_SECONDS,
    HARNESS,
    HIDDEN,
    IDLE,
    PLAYER,
    PLAYING,
    Page,
)
from tests.test_web_feed import FakeModels
from web.app import create_app

PAUSED = "is-paused"
PAUSE_EN = "❚❚ Pause"
PAUSE_RU = "❚❚ Пауза"
PAUSE_BUTTON = re.compile(r'<button\b[^>]*\bid="pause"[^>]*>(.*?)</button>', re.DOTALL)

PAUSE_ELEMENT = "  const pauseButton = Object.assign(element(), { blur() {} });\n"
ELEMENTS = "  const elements = {\n    start, download,"
HELPERS = "    click: async () =>"


def _harness() -> str:
    assert HARNESS.count(ELEMENTS) == 1 and HARNESS.count(HELPERS) == 1
    return HARNESS.replace(
        ELEMENTS, f"{PAUSE_ELEMENT}  const elements = {{\n    pause: pauseButton, start, download,"
    ).replace(
        HELPERS,
        "    pauseClick: async () => { fire(pauseButton.listeners.click); await settle(); },\n"
        "    narrationPaused: () => narration.paused,\n"
        f"{HELPERS}",
    )


def _player(scenario: str) -> dict:
    constants = (
        f"const PLAYER_PATH = {json.dumps(str(PLAYER))};\n"
        f"const I18N_PATH = {json.dumps(str(PLAYER.parent / 'i18n.js'))};\n"
        f"const FILM_SECONDS = {FILM_SECONDS};\n"
    )
    script = (
        f"{constants}{_harness()}\n(async () => {{\n{scenario}\n}})()"
        ".then((out) => console.log(JSON.stringify(out)))"
        ".catch((error) => { console.error(error); process.exit(1); });"
    )
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def pages(tmp_path_factory) -> dict[str, str]:
    """The ready film page in English and in Russian, and the served `feed.css`."""
    settings = Settings(
        data_dir=tmp_path_factory.mktemp("pause"),
        use_fake_embedder=True,
        use_fake_inference=True,
        models_base_url="http://models.invalid:9000",
        require_login=False,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Settings, "build_models_client", lambda self: FakeModels())
        app = create_app(settings)
        conn = app.state.context.conn
        for pid in (1, 2, 3):
            add_photo(
                conn,
                photo_id=pid,
                content_hash=f"h{pid}",
                thumb_key=f"{pid}.jpg",
                width=4000,
                height=3000,
                ai_title=f"caption {pid}",
                shot_at=f"2025-07-12T1{pid}:00:00",
            )
        replace_memories(
            conn, settings.owner_id, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")]
        )
        with TestClient(app) as client:
            client.post("/feed/memory-0/prepare", follow_redirects=False)
            client.app.state.await_feed_build()
            english = client.get("/feed/memory-0").text
            set_setting(conn, settings.owner_id, "ui_language", "ru")
            russian = client.get("/feed/memory-0").text
            css = client.get("/static/feed.css").text
    return {"en": english, "ru": russian, "css": css}


@pytest.fixture(scope="module")
def page(pages) -> Page:
    return Page(pages["en"], pages["css"])


def test_a_ready_film_has_the_pause_button_in_its_action_row(page):
    actions = page.dom().find("feed-actions")
    buttons = [node for node in actions.walk() if node.attrs.get("id") == "pause"]
    assert [(node.tag, "feed-pause" in node.classes) for node in buttons] == [("button", True)]


@pytest.mark.parametrize(("language", "label"), [("en", PAUSE_EN), ("ru", PAUSE_RU)])
def test_the_pause_button_reads_in_the_ui_language(pages, language, label):
    found = PAUSE_BUTTON.search(pages[language])
    assert found is not None
    assert found.group(1).strip() == label


@pytest.mark.parametrize(
    ("states", "shown"),
    [
        pytest.param((), False, id="before-play-or-at-the-end"),
        pytest.param((PAUSED,), False, id="paused"),
        pytest.param((PLAYING,), True, id="playing"),
        pytest.param((PLAYING, EXPORTING), False, id="exporting"),
    ],
)
def test_the_pause_button_is_shown_only_while_the_film_plays(page, states, shown):
    assert page.rendered(page.dom(*states).find("feed-pause")) is shown


def test_the_pause_button_hides_with_the_idle_action_row(page):
    playing = page.look(page.dom(PLAYING).find("feed-pause"))
    idle = page.look(page.dom(PLAYING, IDLE).find("feed-pause"))
    assert (playing["opacity"] > 0, playing["pointer-events"]) == (True, "auto")
    assert idle == HIDDEN


def test_a_click_on_pause_stops_the_picture_and_both_tracks():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = { playing: h.playing(), paused: h.paused() };
      await h.pauseClick();
      const stopped = h.uTime();
      await h.run(1);
      return {
        before,
        playing: h.playing(), paused: h.paused(),
        music_paused: h.musicPaused(), narration_paused: h.narrationPaused(),
        frozen: h.uTime() === stopped, errors: h.errors,
      };
    """)
    assert out == {
        "before": {"playing": True, "paused": False},
        "playing": False,
        "paused": True,
        "music_paused": True,
        "narration_paused": True,
        "frozen": True,
        "errors": [],
    }


def test_a_film_paused_by_the_button_resumes_from_the_overlay():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      await h.pauseClick();
      await h.click();
      await h.run(1);
      return {
        playing: h.playing(), music_paused: h.musicPaused(),
        narration_paused: h.narrationPaused(),
      };
    """)
    assert out == {"playing": True, "music_paused": False, "narration_paused": False}
