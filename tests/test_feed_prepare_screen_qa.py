"""TECH-72 — the Prepare screen of a memory with no film (design §11.1, §11.3): its idea
field and narrator list fold into one closed "Customize the idea and narrator" control,
a stored choice opens it, and the "Tell the story better" panel waits for notes or an
edited narration."""

import json
import pathlib
import subprocess

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from feed import saved_voices as sv
from feed.store import Presentation, film_narrator, read_presentation, save_presentation
from feed.voice import offered
from tests.factories import add_photo
from tests.i18n_qa.support import store_language
from tests.test_feed_build import edit_passage
from tests.test_web_feed import PANEL_HARNESS, FakeModels, _Tree
from web.app import create_app

KEY = "memory-0"
TITLE = "Beach day"
DESCRIPTION = "Warm afternoon."
CUSTOMIZE = "Customize the idea and narrator"
CUSTOMIZE_RU = "Настроить замысел и рассказчика"
PREPARE = "Prepare this memory"
PREPARE_NOTE = "Writes the edit, the narration and a soundtrack on this machine."
IDEA = "grandma's 80th birthday, make it funny, jazz piano"
OTHER_IDEA = "a quiet walk, slow strings"
NOTE = "start with the sea"
DRAFT_TEXT = "The light was silver."
NOT_OFFERED_PRESET = "xenia"
TOO_LONG = ("The idea is longer than this app allows: 1001 characters, at most 1000.")
STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
RU_CATALOG = pathlib.Path(__file__).resolve().parent.parent / "i18n" / "ru.json"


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
    replace_memories(conn, settings.owner_id, [Memory(TITLE, DESCRIPTION, [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


def conn_of(client):
    return client.app.state.context.conn


def group_of(client) -> int:
    return int(conn_of(client).execute(
        "SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])


def stored_idea(client) -> str | None:
    row = conn_of(client).execute("SELECT text FROM memory_ideas WHERE group_id = ?",
                                  (group_of(client),)).fetchone()
    return None if row is None else row["text"]


def store_idea(client, text: str) -> None:
    conn_of(client).execute(
        "INSERT INTO memory_ideas(group_id, text, updated_at) VALUES (?, ?, ?)",
        (group_of(client), text, "2026-12-02T10:00:00Z"))


def ready_film(client, language: str, idea: object = None) -> None:
    save_presentation(conn_of(client), Presentation(
        group_id=group_of(client), language=language, signature="sig", timeline={},
        music_key=None, narration_key="n.wav", status="ready", error=None,
        decisions={"story": {"idea": idea}}))


def prepare(client, data: dict[str, str]):
    response = client.post(f"/feed/{KEY}/prepare", data=data, follow_redirects=False)
    client.app.state.await_feed_build()
    return response


def no_build_started(client) -> bool:
    return (client.app.state.feed_build_thread is None
            and client.app.state.feed_building is None
            and client.app.state.feed_queued is None)


def draft_without_film(client, language: str) -> None:
    """An edited narration for `language` whose film is gone: the build reads it next."""
    prepare(client, {"lang": language})
    edit_passage(conn_of(client), group_of(client), 1, DRAFT_TEXT, language)
    conn_of(client).execute(
        "DELETE FROM memory_presentations WHERE group_id = ? AND language = ?",
        (group_of(client), language))


# --- the served page as a tree --------------------------------------------------------


def page_of(body: str) -> dict:
    tree = _Tree()
    tree.feed(body)
    tree.close()
    return tree.root


def walk(node: dict, ancestors: tuple = ()):
    """Every element under `node` with its ancestors, outermost first."""
    for child in node["children"]:
        if isinstance(child, dict):
            yield child, ancestors
            yield from walk(child, (*ancestors, child))


def text_of(node: dict) -> str:
    parts = [child if isinstance(child, str) else text_of(child) for child in node["children"]]
    return " ".join("".join(parts).split())


def classes(node: dict) -> list[str]:
    return node["attrs"].get("class", "").split()


def prepare_form(root: dict) -> dict:
    forms = [node for node, _ in walk(root)
             if node["tag"] == "form" and node["attrs"].get("method") == "post"
             and node["attrs"].get("action") == f"/feed/{KEY}/prepare"
             and "feed-regen" not in classes(node)]
    assert len(forms) == 1, f"the page has {len(forms)} Prepare forms"
    return forms[0]


def regen_form(root: dict) -> dict:
    forms = [node for node, _ in walk(root)
             if node["tag"] == "form" and "feed-regen" in classes(node)]
    assert len(forms) == 1, f"the page has {len(forms)} Regenerate forms"
    return forms[0]


def customize_block(form: dict) -> dict:
    """The one fold-out block of the Prepare form; its first element is its summary."""
    blocks = [node for node, _ in walk(form) if node["tag"] == "details"]
    assert len(blocks) == 1, f"the Prepare form has {len(blocks)} fold-out blocks"
    return blocks[0]


def summary_of(block: dict) -> dict:
    first = next(child for child in block["children"] if isinstance(child, dict))
    assert first["tag"] == "summary", f"the block starts with <{first['tag']}>"
    return first


def is_open(block: dict) -> bool:
    return "open" in block["attrs"]


def inside(form: dict, block: dict, wanted) -> list[dict]:
    """The elements of `form` that match `wanted` and sit inside `block`."""
    return [node for node, ancestors in walk(form) if wanted(node) and block in ancestors]


def outside_any_block(form: dict, wanted) -> list[dict]:
    return [node for node, ancestors in walk(form)
            if wanted(node) and not any(a["tag"] == "details" for a in ancestors)]


def named(tag: str, name: str):
    return lambda node: node["tag"] == tag and node["attrs"].get("name") == name


def is_note(node: dict) -> bool:
    return node["tag"] == "p" and "feed-note" in classes(node)


def is_idea_button(node: dict) -> bool:
    return node["tag"] == "button" and "data-idea" in node["attrs"]


def is_submit(node: dict) -> bool:
    return node["tag"] == "button" and node["attrs"].get("type") == "submit"


def posted_fields(form: dict) -> dict[str, str]:
    """What a browser posts for `form` untouched: fields in a closed block post too."""
    fields: dict[str, str] = {}
    for node, _ in walk(form):
        name = node["attrs"].get("name")
        if not name or node["tag"] not in ("input", "textarea", "select"):
            continue
        if node["tag"] == "input":
            fields[name] = node["attrs"].get("value", "")
        elif node["tag"] == "textarea":
            fields[name] = "".join(c for c in node["children"] if isinstance(c, str))
        else:
            options = [n for n, _ in walk(node) if n["tag"] == "option"]
            chosen = next((n for n in options if "selected" in n["attrs"]), options[0])
            fields[name] = chosen["attrs"].get("value", text_of(chosen))
    return fields


def selected_narrator(form: dict) -> str:
    return posted_fields(form)["narrator"]


def notes_panel(root: dict) -> dict:
    panels = [node for node, _ in walk(root) if node["attrs"].get("id") == "notes-panel"]
    assert len(panels) == 1, f"the page has {len(panels)} notes panels"
    return panels[0]


def after_scripts(body: str) -> dict:
    """Run the page's own scripts and `feed-notes.js` on `body` in the fake DOM of the
    panel tests; report the panel's state once they settle."""
    scenario = """
      await flush();
      const panel = document.getElementById('notes-panel');
      const list = document.getElementById('notes-list');
      console.log(JSON.stringify({
        hidden: panel.hidden,
        listed: [list.textContent,
                 ...list.querySelectorAll('textarea').map((field) => field.value)].join('\\n'),
      }));
    """
    script = (f"const TREE = {json.dumps(page_of(body))};\n"
              f"const NOTES_JS = {json.dumps((STATIC / 'feed-notes.js').read_text())};\n"
              f"const I18N_JS = {json.dumps((STATIC / 'i18n.js').read_text())};\n"
              "const SESSION = {};\n"
              f"{PANEL_HARNESS}\n(async () => {{\n{scenario}\n}})();")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def feed_page(client, language: str = "en") -> str:
    return client.get(f"/feed/{KEY}?lang={language}").text


# --- AC1: a fresh Prepare screen shows no settings ---------------------------------------


def test_a_fresh_prepare_screen_folds_every_setting_into_one_closed_control(client):
    root = page_of(feed_page(client))
    form = prepare_form(root)
    block = customize_block(form)
    assert not is_open(block)
    assert CUSTOMIZE in text_of(summary_of(block))
    assert len(inside(form, block, named("textarea", "idea"))) == 1
    assert len(inside(form, block, named("select", "narrator"))) == 1
    assert inside(form, block, is_idea_button), "the memory's plot button is in the control"
    assert len(inside(form, block, is_note)) == len([n for n, _ in walk(form) if is_note(n)])
    submit = outside_any_block(form, is_submit)
    assert [text_of(button) for button in submit] == [PREPARE]
    shown = outside_any_block(root, lambda n: n["tag"] in ("h1", "p"))
    texts = [text_of(node) for node in shown]
    assert TITLE in texts and DESCRIPTION in texts
    assert any(text.startswith(PREPARE_NOTE) for text in texts)


def test_the_used_idea_buttons_wait_inside_the_closed_control(client):
    ready_film(client, "ru", OTHER_IDEA)
    form = prepare_form(page_of(feed_page(client, "en")))
    block = customize_block(form)
    assert not is_open(block)
    ideas = [node["attrs"]["data-idea"] for node in inside(form, block, is_idea_button)]
    assert sorted(ideas) == sorted([OTHER_IDEA, DESCRIPTION])
    assert outside_any_block(form, is_idea_button) == []


# --- AC2: the summary is the control's own toggle -----------------------------------------


def test_the_customize_summary_is_the_toggle_of_the_settings(client):
    form = prepare_form(page_of(feed_page(client)))
    block = customize_block(form)
    summary = summary_of(block)
    assert text_of(summary) == CUSTOMIZE
    assert [n for n, _ in walk(summary) if n["tag"] in ("input", "select", "textarea")] == []
    assert inside(form, block, named("textarea", "idea"))
    assert inside(form, block, named("select", "narrator"))


# --- AC3: Prepare with the control closed posts what the page posts today ------------------


def test_prepare_with_the_control_closed_starts_an_automatic_film_with_no_idea(client):
    form = prepare_form(page_of(feed_page(client)))
    assert not is_open(customize_block(form))
    fields = posted_fields(form)
    assert fields == {"lang": "en", "idea": "", "narrator": ""}
    assert prepare(client, fields).status_code == 303
    assert stored_idea(client) is None
    assert sv.read_narrator(conn_of(client), group_of(client), "en") is None
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert film is not None and film.status == "ready"
    assert film.decisions["story"].get("idea") is None
    narrator = film_narrator(film.decisions)
    assert narrator is not None and narrator.chosen_by != "user"


def test_prepare_with_the_control_closed_does_not_post_an_offered_idea(client):
    ready_film(client, "ru", OTHER_IDEA)
    form = prepare_form(page_of(feed_page(client, "en")))
    assert not is_open(customize_block(form))
    fields = posted_fields(form)
    assert fields["idea"] == ""
    prepare(client, fields)
    assert stored_idea(client) is None
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert film is not None and film.decisions["story"].get("idea") is None


# --- AC4: values set in the opened control reach the film --------------------------------


def test_an_idea_and_a_preset_set_in_the_control_reach_the_film(client):
    form = prepare_form(page_of(feed_page(client)))
    block = customize_block(form)
    (select,) = inside(form, block, named("select", "narrator"))
    presets = [n["attrs"]["value"] for n, _ in walk(select)
               if n["tag"] == "option" and n["attrs"].get("value", "").startswith("preset:")]
    assert presets, "the control offers preset voices"
    assert inside(form, block, named("textarea", "idea"))
    fields = posted_fields(form) | {"idea": IDEA, "narrator": presets[0]}
    assert prepare(client, fields).status_code == 303
    assert stored_idea(client) == IDEA
    speaker = presets[0].removeprefix("preset:")
    assert sv.read_narrator(conn_of(client), group_of(client), "en") == sv.NarratorChoice(
        None, speaker)
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert film is not None and film.status == "ready"
    assert film.decisions["story"].get("idea") == IDEA
    narrator = film_narrator(film.decisions)
    assert narrator is not None and narrator.chosen_by == "user"


def test_an_over_long_idea_typed_in_the_control_is_refused_and_starts_nothing(client):
    form = prepare_form(page_of(feed_page(client)))
    (field,) = inside(form, customize_block(form), named("textarea", "idea"))
    assert field["attrs"].get("maxlength") == "1000"
    narrator = f"preset:{offered('en')[0].name}"
    response = prepare(client, posted_fields(form) | {"idea": "a" * 1001, "narrator": narrator})
    assert response.status_code == 422
    assert response.json()["detail"] == TOO_LONG
    assert stored_idea(client) is None
    assert sv.read_narrator(conn_of(client), group_of(client), "en") is None
    assert no_build_started(client)


# --- AC5: a stored choice opens the control on load ---------------------------------------


def test_a_stored_idea_opens_the_control_with_the_idea_in_it(client):
    store_idea(client, IDEA)
    form = prepare_form(page_of(feed_page(client)))
    block = customize_block(form)
    assert is_open(block)
    (field,) = inside(form, block, named("textarea", "idea"))
    assert "".join(c for c in field["children"] if isinstance(c, str)) == IDEA


def test_a_stored_preset_opens_the_control_with_the_preset_selected(client):
    speaker = offered("en")[0].name
    sv.set_narrator(conn_of(client), group_of(client), "en", preset_speaker=speaker)
    form = prepare_form(page_of(feed_page(client)))
    assert is_open(customize_block(form))
    assert selected_narrator(form) == f"preset:{speaker}"


def test_a_stored_preset_that_cannot_narrate_opens_the_control(client):
    sv.set_narrator(conn_of(client), group_of(client), "en", preset_speaker=NOT_OFFERED_PRESET)
    form = prepare_form(page_of(feed_page(client)))
    assert is_open(customize_block(form))
    assert selected_narrator(form) == f"preset:{NOT_OFFERED_PRESET}"


def test_a_narrator_stored_for_another_language_keeps_the_control_closed(client):
    speaker = offered("ru")[0].name
    sv.set_narrator(conn_of(client), group_of(client), "ru", preset_speaker=speaker)
    en_form = prepare_form(page_of(feed_page(client, "en")))
    assert not is_open(customize_block(en_form))
    assert selected_narrator(en_form) == ""
    ru_form = prepare_form(page_of(feed_page(client, "ru")))
    assert is_open(customize_block(ru_form))


# --- AC6: no notes panel on a fresh Prepare screen ---------------------------------------


def test_a_fresh_prepare_screen_renders_the_notes_panel_hidden(client):
    panel = notes_panel(page_of(feed_page(client)))
    assert "hidden" in panel["attrs"]


def test_the_notes_script_keeps_the_panel_hidden_on_a_fresh_prepare_screen(client):
    assert after_scripts(feed_page(client))["hidden"] is True


def test_an_edited_narration_in_another_language_does_not_show_the_panel(client):
    draft_without_film(client, "ru")
    assert after_scripts(feed_page(client, "en"))["hidden"] is True


# --- AC7: notes or an edited narration still show the panel ------------------------------


def test_a_note_brings_the_panel_to_the_prepare_screen(client):
    assert after_scripts(feed_page(client))["hidden"] is True
    assert client.post(f"/feed/{KEY}/note", data={"at": 0, "text": NOTE}).status_code == 200
    shown = after_scripts(feed_page(client))
    assert shown["hidden"] is False
    assert NOTE in shown["listed"]


def test_an_edited_narration_without_a_film_shows_the_panel_for_its_language(client):
    draft_without_film(client, "en")
    shown = after_scripts(feed_page(client, "en"))
    assert shown["hidden"] is False
    assert DRAFT_TEXT in shown["listed"]
    assert after_scripts(feed_page(client, "ru"))["hidden"] is True


# --- AC8: a ready film's page is unchanged ------------------------------------------------


def test_a_ready_film_keeps_its_regenerate_fields_while_the_prepare_screen_folds_them(client):
    prepare(client, {"lang": "en"})
    ready_body = feed_page(client, "en")
    ready = page_of(ready_body)
    regen = regen_form(ready)
    assert outside_any_block(regen, named("textarea", "idea"))
    assert outside_any_block(regen, named("select", "narrator"))
    assert [n for n, _ in walk(regen) if n["tag"] == "details"] == []
    assert CUSTOMIZE not in ready_body
    assert notes_panel(ready)
    assert after_scripts(ready_body)["hidden"] is True
    prepare_screen = prepare_form(page_of(feed_page(client, "ru")))
    assert CUSTOMIZE in text_of(summary_of(customize_block(prepare_screen)))


# --- AC9: the control in Russian ----------------------------------------------------------


def test_the_control_reads_in_russian_with_the_russian_ui(client):
    store_language(client, "ru")
    form = prepare_form(page_of(feed_page(client)))
    assert text_of(summary_of(customize_block(form))) == CUSTOMIZE_RU
    catalog = json.loads(RU_CATALOG.read_text(encoding="utf-8"))
    assert catalog.get(CUSTOMIZE) == CUSTOMIZE_RU
