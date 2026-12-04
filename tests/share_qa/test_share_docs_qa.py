"""TECH-84 AC13: the design describes the player, the share, the tunnel and the table, and
the new UI speaks Russian."""

import re
from pathlib import Path

from db.settings import set_setting
from feed.store import Presentation, save_presentation
from tests.share_qa.support import (
    LOGIN,
    NOT_AVAILABLE,
    OWNER,
    PASSWORD,
    has_cyrillic,
    open_share,
    visible_text,
)

DESIGN = Path(__file__).resolve().parents[2] / "docs" / "design.md"
HTMX = {"HX-Request": "true"}
PANEL_WORDS = ("Create link", "Copy", "Revoke")


def _section(doc: str, number: str) -> str:
    """The text of section `number` (`5`, `6`, `11.4`, `14`) up to the next one of its level."""
    level = "###" if "." in number else "##"
    start = re.search(rf"^{level} {re.escape(number)}\b.*$", doc, re.MULTILINE)
    assert start is not None, f"design.md has no §{number}"
    rest = doc[start.end():]
    end = re.search(rf"^#{{2,{len(level)}}} \d", rest, re.MULTILINE)
    return start.group(0) + (rest[:end.start()] if end else rest)


def test_the_design_describes_the_player_the_share_the_tunnel_and_the_table():
    doc = DESIGN.read_text(encoding="utf-8")

    sharing = _section(doc, "11.4")
    assert "shar" in sharing.lower().splitlines()[0]
    for term in ("film_shares", "cloudflared", "/s/", "JWT"):
        assert term in sharing, term
    architecture = _section(doc, "5")
    mermaid = re.findall(r"```mermaid\n(.*?)```", architecture, re.DOTALL)
    assert mermaid and "cloudflared" in mermaid[0] and "player" in mermaid[0].lower()
    assert "film_shares" in _section(doc, "6")
    assert "player" in _section(doc, "14")


def test_the_share_panel_speaks_russian(app_client, conn):
    set_setting(conn, OWNER, "ui_language", "ru")
    app_client.post("/feed/memory-0/share?lang=en",
                    data={"lang": "en", "days": 7, "login": "", "password": ""}, headers=HTMX)

    panel = visible_text(app_client.get("/feed/memory-0/share?lang=en", headers=HTMX).text)

    assert has_cyrillic(panel)
    for word in PANEL_WORDS:
        assert word not in panel, word


def test_a_russian_films_player_says_its_words_in_russian(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film, "ru")

    page = visible_text(player.get(f"/s/{token}").text)

    assert "▶ Смотреть" in page
    assert "▶ Play" not in page


def test_a_russian_films_locked_and_not_available_pages_speak_russian(
    settings, conn, library, player,
):
    _, locked = open_share(conn, settings, library.film, "ru", login=LOGIN, password=PASSWORD)
    _, open_link = open_share(conn, settings, library.film, "ru")
    save_presentation(conn, Presentation(
        group_id=library.film, language="ru", signature="sig", timeline={},
        music_key=None, narration_key=None, status="failed", error="boom", decisions={}))

    form = visible_text(player.get(f"/s/{locked}").text)
    gone = visible_text(player.get(f"/s/{open_link}").text)

    assert has_cyrillic(form)
    assert "password" not in form.lower()
    assert has_cyrillic(gone)
    assert NOT_AVAILABLE not in gone
