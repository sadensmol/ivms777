"""TECH-81 — the film page shows the app's live resource bar while its film is made or
waits (design §13 `/feed/{key}`, docs/ui.md "Resource bar"), and nowhere else on it."""

import pathlib
import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from feed.store import Presentation, save_presentation
from tests.factories import add_photo
from tests.test_web_feed import FakeModels, _Tree
from web.app import create_app

KEY = "memory-0"
OTHER_KEY = "memory-9"
PAGE = f"/feed/{KEY}"
BAR_ID = "resbar"
BAR_SCRIPT = "/static/resources.js"
SHELL_PAGE = "/library"
ROOT = pathlib.Path(__file__).resolve().parent.parent
FEED_CSS = ROOT / "web" / "static" / "feed.css"
DESIGN = ROOT / "docs" / "design.md"
UI_DOC = ROOT / "docs" / "ui.md"


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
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
    with TestClient(app) as test_client:
        yield test_client
        test_client.app.state.feed_building = None
        test_client.app.state.feed_queued = None


def ready_film(client, language: str) -> None:
    conn = client.app.state.context.conn
    group_id = int(conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])
    save_presentation(
        conn,
        Presentation(
            group_id=group_id,
            language=language,
            signature="sig",
            timeline={},
            music_key=None,
            narration_key="n.wav",
            status="ready",
            error=None,
            decisions={},
        ),
    )


def page_tree(body: str) -> dict:
    tree = _Tree()
    tree.feed(body)
    tree.close()
    return tree.root


def elements(node: dict, ancestors: tuple = ()):
    """Every element under `node` in document order, with its ancestors outermost first."""
    for child in node["children"]:
        if isinstance(child, dict):
            yield child, ancestors
            yield from elements(child, (*ancestors, child))


def classes(element: dict) -> set[str]:
    return set(element["attrs"].get("class", "").split())


def bar_of(tree: dict) -> tuple[dict, tuple] | None:
    for element, ancestors in elements(tree):
        if element["attrs"].get("id") == BAR_ID:
            return element, ancestors
    return None


def script_sources(tree: dict) -> list[str]:
    return [
        element["attrs"]["src"]
        for element, _ in elements(tree)
        if element["tag"] == "script" and "src" in element["attrs"]
    ]


def bar_script_sources(tree: dict) -> list[str]:
    return [src for src in script_sources(tree) if urlsplit(src).path == BAR_SCRIPT]


def has_bar(body: str) -> bool:
    tree = page_tree(body)
    return bar_of(tree) is not None and bool(bar_script_sources(tree))


def assert_no_bar(body: str) -> None:
    tree = page_tree(body)
    assert bar_of(tree) is None, "the page renders the resource bar"
    assert bar_script_sources(tree) == [], "the page loads the resource bar script"


def assert_bar_in_the_action_row(body: str) -> None:
    tree = page_tree(body)
    found = bar_of(tree)
    assert found is not None, "the building film page has no resource bar"
    bar, ancestors = found
    assert any(classes(a) & {"feed-actions"} for a in ancestors), (
        "the resource bar is not in the film page's top control row"
    )
    assert any(a["tag"] == "header" for a in ancestors), "the resource bar is not in the header"
    order = [element for element, _ in elements(tree)]
    close = next(element for element in order if "feed-close" in classes(element))
    assert order.index(bar) < order.index(close), "× is not at the right end, after the bar"
    assert bar_script_sources(tree), "the building film page does not load resources.js"


# --- AC1: the bar while a film of this memory and language is made --------------------


def test_a_film_being_made_shows_the_bar_in_its_top_row_with_the_shells_script(client):
    client.app.state.feed_building = (KEY, "en")

    body = client.get(f"{PAGE}?lang=en").text

    assert_bar_in_the_action_row(body)
    shell = bar_script_sources(page_tree(client.get(SHELL_PAGE).text))
    film = bar_script_sources(page_tree(body))
    assert len(film) == 1, film
    assert parse_qs(urlsplit(film[0]).query).get("v") == parse_qs(urlsplit(shell[0]).query)["v"]


def test_an_unknown_language_shows_the_bar_of_the_default_languages_build(client):
    client.app.state.feed_building = (KEY, "en")

    body = client.get(f"{PAGE}?lang=xx").text

    assert_bar_in_the_action_row(body)


# --- AC2: the bar while the film waits behind another film ----------------------------


def test_a_film_waiting_behind_another_shows_the_bar(client):
    client.app.state.feed_building = (OTHER_KEY, "ru")
    client.app.state.feed_queued = (KEY, "en")

    body = client.get(f"{PAGE}?lang=en").text

    assert "feed-bar" in body
    assert_bar_in_the_action_row(body)


def test_a_film_waiting_behind_its_other_language_shows_the_bar(client):
    client.app.state.feed_building = (KEY, "ru")
    client.app.state.feed_queued = (KEY, "en")

    body = client.get(f"{PAGE}?lang=en").text

    assert_bar_in_the_action_row(body)


# --- AC3: the player has no bar; the build's end takes it away -------------------------


def test_a_regenerated_film_shows_the_bar_until_its_build_ends(client):
    ready_film(client, "en")
    assert_no_bar(client.get(f"{PAGE}?lang=en").text)

    client.app.state.feed_building = (KEY, "en")
    assert has_bar(client.get(f"{PAGE}?lang=en").text), "regenerating shows no resource bar"

    client.app.state.feed_building = None
    player = client.get(f"{PAGE}?lang=en").text
    assert "feed-gl.js" in player
    assert_no_bar(player)


# --- AC4: the idle Prepare screen has no bar --------------------------------------------


def test_the_prepare_screen_shows_the_bar_only_once_its_build_starts(client):
    idle = client.get(f"{PAGE}?lang=en").text
    assert "Prepare this memory" in idle
    assert_no_bar(idle)

    client.app.state.feed_building = (KEY, "en")
    assert has_bar(client.get(f"{PAGE}?lang=en").text), "the started build shows no resource bar"


def test_a_build_of_the_other_language_puts_the_bar_only_on_that_language(client):
    client.app.state.feed_building = (KEY, "ru")

    english = client.get(f"{PAGE}?lang=en").text
    russian = client.get(f"{PAGE}?lang=ru").text

    assert_no_bar(english)
    assert has_bar(russian), "the language being made shows no resource bar"


# --- AC5, AC7: the bar's style on the film page -----------------------------------------


def css_rules(text: str) -> list[tuple[list[str], str]]:
    """(selectors, declarations) of every plain rule; @media bodies are read as rules."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    rules = []
    for selectors, body in re.findall(r"([^{}@]+)\{([^{}]*)\}", text):
        names = [s.strip() for s in selectors.split(",") if s.strip()]
        rules.append((names, body))
    return rules


def compound_matches(selector: str, element: dict) -> bool:
    """Whether the selector's last compound (tag, #id, .class) names this element."""
    last = re.split(r"[\s>+~]+", selector.strip())[-1]
    last = re.sub(r"::?[\w-]+(\([^)]*\))?|\[[^\]]*\]", "", last)
    tag = re.match(r"^[a-zA-Z][\w-]*", last)
    if tag and tag.group(0).lower() != element["tag"]:
        return False
    ids = re.findall(r"#([\w-]+)", last)
    names = re.findall(r"\.([\w-]+)", last)
    if not (tag or ids or names):
        return False
    return all(i == element["attrs"].get("id") for i in ids) and set(names) <= classes(element)


def declares(body: str, prop: str, pattern: str) -> bool:
    return re.search(rf"(^|;)\s*{prop}\s*:\s*{pattern}", body, flags=re.IGNORECASE) is not None


def building_bar(client) -> tuple[dict, tuple]:
    client.app.state.feed_building = (KEY, "en")
    found = bar_of(page_tree(client.get(f"{PAGE}?lang=en").text))
    assert found is not None, "the building film page has no resource bar"
    return found


def test_the_build_screen_hides_neither_the_bar_nor_its_row(client):
    bar, ancestors = building_bar(client)
    rules = css_rules(FEED_CSS.read_text(encoding="utf-8"))

    hiding = [
        s
        for names, body in rules
        for s in names
        if ".is-building" in s
        and (declares(body, "display", "none") or declares(body, "visibility", "hidden"))
    ]
    assert hiding, "feed.css has no build-screen hide rule to check"
    for element in (bar, *ancestors):
        hidden_by = [s for s in hiding if compound_matches(s, element)]
        assert hidden_by == [], f"{element['tag']} {element['attrs']} is hidden by {hidden_by}"
    styled = [body for names, body in rules for s in names if compound_matches(s, bar)]
    assert styled, "feed.css has no rule for the resource bar"
    assert any(declares(body, "font(-family)?", r"[^;]*monospace") for body in styled), (
        "the bar does not read in the nav bar's monospace"
    )


def test_the_bar_wraps_in_the_wrapping_row_and_never_covers_close(client):
    bar, ancestors = building_bar(client)
    rules = css_rules(FEED_CSS.read_text(encoding="utf-8"))

    styled = [body for names, body in rules for s in names if compound_matches(s, bar)]
    assert styled, "feed.css has no rule for the resource bar"
    for body in styled:
        assert not declares(body, "white-space", "nowrap"), "the bar cannot wrap"
        assert not declares(body, "position", "(absolute|fixed)"), "the bar can cover ×"
    row = next(a for a in ancestors if "feed-actions" in classes(a))
    row_rules = [body for names, body in rules for s in names if compound_matches(s, row)]
    assert any(declares(body, "flex-wrap", "wrap") for body in row_rules), (
        "the bar's row does not wrap on a narrow window"
    )


# --- AC8: the design doc and the UI doc --------------------------------------------------


def between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def test_the_design_docs_film_page_entry_names_the_resource_bar_while_a_film_is_made():
    design = DESIGN.read_text(encoding="utf-8")
    entry = between(design[design.index("## 13. UI") :], "- **`/feed/{key}`**", "\n- **").casefold()

    assert "resource bar" in entry


def test_the_ui_docs_resource_bar_entry_names_the_film_page():
    ui = UI_DOC.read_text(encoding="utf-8")
    entry = between(ui, "- **Resource bar**", "\n- **").casefold()

    assert "film" in entry


def test_the_ui_docs_film_page_names_the_resource_bar():
    ui = UI_DOC.read_text(encoding="utf-8")
    route = between(ui, "- `/feed/{key}`", "\n- `/").casefold()

    assert "resource bar" in route
