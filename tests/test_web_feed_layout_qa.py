"""TECH-71 — the film page's settings fold into one bar like "Tell the story better", the
lit ↻ Regenerate is the real submit button, and the idea field grows with its text
(design §11.1 "Controls", §11.3). The look itself is checked by hand."""

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from tests.factories import add_photo
from tests.i18n_qa.support import store_language
from tests.test_web_feed import (
    PANEL_HARNESS,
    FakeModels,
    _change,
    _film_rows,
    _narrated,
    _Tree,
)
from web.app import create_app

KEY = "memory-0"
PAGE = f"/feed/{KEY}"
PREPARE = f"/feed/{KEY}/prepare"
DESCRIPTION = "Warm afternoon."
TYPED_IDEA = "grandma's 80th birthday, make it funny, jazz piano"
REFUSAL = "This voice is being deleted."
SETTINGS_KEY = "ivms777.settings.collapsed"
NOTES_KEY = "ivms777.notes.collapsed"
STATIC = Path(__file__).resolve().parent.parent / "web" / "static"

# Runs after the harness has built the fake DOM and before the page's scripts: gives
# elements the `form`, `matches` and `closest` a browser has, and a localStorage this
# test controls (seeded from LOCAL, throwing on every call when STORAGE_THROWS).
HARNESS_ANCHOR = "for (const script of doc.querySelectorAll('script')) {"
BROWSER_EXTRAS = r"""
Object.defineProperty(El.prototype, 'form', {
  get() {
    for (let node = this.parentNode; node; node = node.parentNode) {
      if (node.localName === 'form') return node;
    }
    return null;
  },
});
El.prototype.matches = function matches(selector) {
  return matchesChain(this, selector.trim().split(/\s+/).map(compound));
};
El.prototype.closest = function closest(selector) {
  for (let node = this; node instanceof El; node = node.parentNode) {
    if (node.matches(selector)) return node;
  }
  return null;
};
h.local = new Map(Object.entries(LOCAL));
const denied = () => { throw new Error('SecurityError: storage is disabled'); };
Object.defineProperty(globalThis, 'localStorage', {
  value: {
    getItem: (k) => (STORAGE_THROWS ? denied() : (h.local.get(k) ?? null)),
    setItem: (k, v) => (STORAGE_THROWS ? denied() : h.local.set(k, String(v))),
    removeItem: (k) => (STORAGE_THROWS ? denied() : h.local.delete(k)),
  },
  configurable: true,
});
globalThis.requestAnimationFrame = (run) => { h.timers.push(run); return h.timers.length; };
"""

# The settings region and its toggle as the scenario sees them; `missing` when the page
# has no fold at all.
SETTINGS_STATE = r"""
const region = document.getElementById('settings');
const toggle = document.getElementById('settings-toggle');
const settingsState = () => (region && toggle ? {
  folded: region.classList.contains('is-collapsed'),
  expanded: toggle.getAttribute('aria-expanded'),
} : { missing: true });
"""

FOLDED = {"folded": True, "expanded": "false"}
OPEN = {"folded": False, "expanded": "true"}


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, settings.owner_id,
                     [Memory("Beach day", DESCRIPTION, [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


def _run_page(client, scenario: str, *, local: dict[str, str] | None = None,
              storage_throws: bool = False) -> dict:
    """Run the served film page's scripts in the fake DOM under node; `scenario` prints
    one JSON object. `local` is what localStorage already holds."""
    tree = _Tree()
    tree.feed(client.get(PAGE).text)
    assert HARNESS_ANCHOR in PANEL_HARNESS, "the shared harness changed its script loop"
    harness = PANEL_HARNESS.replace(HARNESS_ANCHOR, f"{BROWSER_EXTRAS}\n{HARNESS_ANCHOR}", 1)
    script = (f"const TREE = {json.dumps(tree.root)};\n"
              f"const NOTES_JS = {json.dumps((STATIC / 'feed-notes.js').read_text())};\n"
              f"const I18N_JS = {json.dumps((STATIC / 'i18n.js').read_text())};\n"
              f"const SESSION = {{}};\n"
              f"const LOCAL = {json.dumps(local or {})};\n"
              f"const STORAGE_THROWS = {json.dumps(storage_throws)};\n"
              f"{harness}\n{SETTINGS_STATE}\n(async () => {{\n{scenario}\n}})();")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _elements(node: dict) -> Iterator[dict]:
    for child in node["children"]:
        if isinstance(child, dict):
            yield child
            yield from _elements(child)


def _classes(node: dict) -> list[str]:
    return node["attrs"].get("class", "").split()


def _text(node: dict) -> str:
    return "".join(child if isinstance(child, str) else _text(child)
                   for child in node["children"])


def _by_id(root: dict, element_id: str) -> dict | None:
    return next((el for el in _elements(root) if el["attrs"].get("id") == element_id), None)


def _page_tree(client) -> dict:
    tree = _Tree()
    tree.feed(client.get(PAGE).text)
    return tree.root


def test_a_ready_film_shows_its_settings_as_a_bar_with_regenerate_and_a_toggle(client):
    _narrated(client)
    root = _page_tree(client)

    region = _by_id(root, "settings")
    assert region is not None, "the ready film has no #settings region"
    assert "feed-settings" in _classes(region)
    assert not [el for el in _elements(region) if el["tag"] == "details"]
    form = next(el for el in _elements(region)
                if el["tag"] == "form" and _classes(el) == ["feed-regen"])
    assert form["attrs"]["action"] == PREPARE
    bar = next((el for el in _elements(form) if "feed-settings-bar" in _classes(el)), None)
    assert bar is not None, "the settings form has no .feed-settings-bar"
    bar_buttons = [el for el in _elements(bar) if el["tag"] == "button"]
    assert bar_buttons[0]["attrs"].get("type") == "submit"
    assert "↻ Regenerate" in _text(bar_buttons[0])
    toggle = bar_buttons[1]
    assert toggle["attrs"].get("id") == "settings-toggle"
    assert toggle["attrs"].get("type") == "button"
    assert toggle["attrs"].get("aria-controls") == "settings-body"
    assert "Film settings" in _text(toggle)
    first_button = next(el for el in _elements(form) if el["tag"] == "button")
    assert first_button is bar_buttons[0], "↻ Regenerate is not the form's first button"

    body = _by_id(region, "settings-body")
    assert body is not None, "the settings region has no #settings-body"
    assert "This film:" in _text(body)
    assert [el for el in _elements(body)
            if el["tag"] == "textarea" and el["attrs"].get("name") == "idea"]
    assert [el for el in _elements(body)
            if el["tag"] == "select" and el["attrs"].get("name") == "narrator"]


def test_the_settings_are_folded_on_the_first_visit(client):
    _narrated(client)
    out = _run_page(client, "console.log(JSON.stringify(settingsState()));")
    assert out == FOLDED


def test_the_toggle_unfolds_and_folds_the_settings_and_remembers_each_click(client):
    _narrated(client)
    out = _run_page(client, f"""
      if (!toggle) {{ console.log(JSON.stringify({{ missing: true }})); return; }}
      const stored = () => h.local.get('{SETTINGS_KEY}') ?? null;
      toggle.fire('click');
      const opened = {{ ...settingsState(), stored: stored() }};
      toggle.fire('click');
      const closed = {{ ...settingsState(), stored: stored() }};
      console.log(JSON.stringify({{ opened, closed }}));
    """)
    assert out == {"opened": {**OPEN, "stored": "0"}, "closed": {**FOLDED, "stored": "1"}}


def test_settings_left_open_in_this_browser_open_again_on_reload(client):
    _narrated(client)
    out = _run_page(client, "console.log(JSON.stringify(settingsState()));",
                    local={SETTINGS_KEY: "0"})
    assert out == OPEN


def test_storage_that_throws_leaves_the_settings_folded_and_the_toggle_working(client):
    _narrated(client)
    out = _run_page(client, """
      const loaded = settingsState();
      if (toggle) { toggle.fire('click'); }
      console.log(JSON.stringify({ loaded, clicked: settingsState() }));
    """, storage_throws=True)
    assert out == {"loaded": FOLDED, "clicked": OPEN}


def test_folding_the_settings_and_the_notes_sheet_do_not_touch_each_other(client):
    _narrated(client)
    out = _run_page(client, f"""
      const notes = document.getElementById('notes-panel');
      const notesToggle = document.getElementById('notes-toggle');
      if (!toggle) {{ console.log(JSON.stringify({{ missing: true }})); return; }}
      const notesBefore = notes.classList.contains('is-collapsed');
      toggle.fire('click');
      const notesAfterSettingsClick = notes.classList.contains('is-collapsed');
      const notesKey = h.local.get('{NOTES_KEY}') ?? null;
      const settingsBefore = settingsState();
      notesToggle.fire('click');
      console.log(JSON.stringify({{
        notesUnchanged: notesBefore === notesAfterSettingsClick,
        notesKey,
        settingsUnchanged: JSON.stringify(settingsBefore) === JSON.stringify(settingsState()),
        settingsKey: h.local.get('{SETTINGS_KEY}') ?? null,
      }}));
    """)
    assert out == {"notesUnchanged": True, "notesKey": None, "settingsUnchanged": True,
                   "settingsKey": "0"}


def test_a_changed_draft_lights_regenerate_and_no_idea_button(client):
    _narrated(client)
    _change(client, 0, "Other words.", _film_rows(client))
    out = _run_page(client, """
      const form = document.querySelector('form.feed-regen');
      const ideas = form.querySelectorAll('.feed-idea-suggestion');
      console.log(JSON.stringify({
        ideas: ideas.length,
        regenerateLit: form.querySelector('button[type="submit"]').classList.contains('is-stale'),
        ideasLit: ideas.filter((button) => button.classList.contains('is-stale')).length,
      }));
    """)
    assert out["ideas"] >= 1, "the page offers no idea button, so the case is not reproduced"
    assert out["regenerateLit"] is True
    assert out["ideasLit"] == 0


def test_regenerate_with_folded_settings_posts_the_typed_idea_and_narrator(client):
    _narrated(client)
    out = _run_page(client, f"""
      const form = document.querySelector('form.feed-regen');
      const folded = settingsState().folded === true;
      form.querySelector('textarea[name="idea"]').value = {json.dumps(TYPED_IDEA)};
      form.fire('submit');
      await flush();
      const call = h.fetches.find((fetched) => fetched.url === '{PREPARE}');
      console.log(JSON.stringify({{ folded, posted: call ? call.body : null }}));
    """)
    assert out["folded"] is True
    assert out["posted"] is not None, "↻ Regenerate posted nothing"
    assert out["posted"]["idea"] == TYPED_IDEA
    assert out["posted"]["narrator"] == ""
    assert out["posted"]["lang"] == "en"


def test_a_refused_regenerate_shows_its_reason_while_the_settings_stay_folded(client):
    _narrated(client)
    out = _run_page(client, f"""
      const form = document.querySelector('form.feed-regen');
      const body = document.getElementById('settings-body');
      form.fire('submit');
      await flush();
      const at = h.fetches.findIndex((fetched) => fetched.url === '{PREPARE}');
      if (at >= 0) {{ await h.answer(at, 409, {{ detail: {json.dumps(REFUSAL)} }}); }}
      const line = form.nextElementSibling;
      const shown = line && line.classList.contains('feed-refused') ? line : null;
      console.log(JSON.stringify({{
        settings: settingsState(),
        refused: shown ? shown.textContent : null,
        insideFoldedBody: shown && body ? body.contains(shown) : null,
        insideRegion: shown && region ? region.contains(shown) : null,
      }}));
    """)
    assert out == {"settings": FOLDED, "refused": REFUSAL, "insideFoldedBody": False,
                   "insideRegion": True}


def test_the_idea_field_grows_to_its_text_as_it_is_typed(client):
    _narrated(client)
    out = _run_page(client, """
      if (toggle && region.classList.contains('is-collapsed')) { toggle.fire('click'); }
      await h.tick();
      const field = document.querySelector('form.feed-regen textarea[name="idea"]');
      field.scrollHeight = 137;
      field.value = 'a long idea that needs a third and a fourth line to be read';
      field.fire('input');
      await h.tick();
      console.log(JSON.stringify({ height: field.style.height ?? null }));
    """)
    assert out == {"height": "137px"}


def test_an_idea_button_fills_the_field_and_grows_it(client):
    _narrated(client)
    out = _run_page(client, """
      if (toggle && region.classList.contains('is-collapsed')) { toggle.fire('click'); }
      await h.tick();
      const form = document.querySelector('form.feed-regen');
      const field = form.querySelector('textarea[name="idea"]');
      const button = form.querySelector('.feed-idea-suggestion');
      field.scrollHeight = 96;
      button.fire('click');
      await h.tick();
      console.log(JSON.stringify({ value: field.value, height: field.style.height ?? null }));
    """)
    assert out == {"value": DESCRIPTION, "height": "96px"}


def test_unfolding_the_settings_measures_the_idea_field_again(client):
    _narrated(client)
    out = _run_page(client, """
      const field = document.querySelector('form.feed-regen textarea[name="idea"]');
      field.scrollHeight = 88;
      if (toggle) { toggle.fire('click'); }
      await h.tick();
      console.log(JSON.stringify({ settings: settingsState(),
                                   height: field.style.height ?? null }));
    """)
    assert out == {"settings": OPEN, "height": "88px"}


def test_the_prepare_forms_idea_field_grows_to_its_text(client):
    out = _run_page(client, f"""
      const field = document.querySelector('form[action="{PREPARE}"] textarea[name="idea"]');
      field.scrollHeight = 111;
      field.value = 'a long idea that needs a third line';
      field.fire('input');
      await h.tick();
      console.log(JSON.stringify({{ regen: document.querySelector('form.feed-regen') !== null,
                                   height: field.style.height ?? null }}));
    """)
    assert out == {"regen": False, "height": "111px"}


def test_the_settings_toggle_reads_russian_in_the_russian_ui(client):
    store_language(client, "ru")
    _narrated(client)
    toggle = _by_id(_page_tree(client), "settings-toggle")
    assert toggle is not None, "the ready film has no settings toggle"
    assert "Настройки фильма" in _text(toggle)
    assert "Film settings" not in _text(toggle)


def test_the_settings_toggle_reads_english_in_the_english_ui(client):
    store_language(client, "en")
    _narrated(client)
    toggle = _by_id(_page_tree(client), "settings-toggle")
    assert toggle is not None, "the ready film has no settings toggle"
    assert "Film settings" in _text(toggle)
