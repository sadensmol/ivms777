"""TECH-84 AC13: the design describes the player, the JWT, the password, the tunnel and the
new `share_links` columns, and the new UI speaks Russian."""

import re
from pathlib import Path

from db.settings import set_setting
from tests.share_qa.support import LOGIN, OWNER, PASSWORD, has_cyrillic, open_link, visible_text

DESIGN = Path(__file__).resolve().parents[2] / "docs" / "design.md"


def _section(doc: str, number: str) -> str:
    """The text of section `number` (`5`, `6`, `11.4`, `14`) up to the next one of its level."""
    level = "###" if "." in number else "##"
    start = re.search(rf"^{level} {re.escape(number)}\b.*$", doc, re.MULTILINE)
    assert start is not None, f"design.md has no §{number}"
    rest = doc[start.end():]
    end = re.search(rf"^#{{2,{len(level)}}} \d", rest, re.MULTILINE)
    return start.group(0) + (rest[:end.start()] if end else rest)


def test_the_design_describes_the_player_the_jwt_the_password_and_the_tunnel():
    doc = DESIGN.read_text(encoding="utf-8")

    player = _section(doc, "11.4")
    assert "player" in player.lower().splitlines()[0]
    for term in ("share_links", "cloudflared", "JWT", "password", "/s/"):
        assert term in player, term
    architecture = _section(doc, "5")
    mermaid = re.findall(r"```mermaid\n(.*?)```", architecture, re.DOTALL)
    assert mermaid and "cloudflared" in mermaid[0] and "player" in mermaid[0].lower()
    data_model = _section(doc, "6")
    assert "share_links" in data_model and "password_hash" in data_model
    assert "player" in _section(doc, "14")


def test_a_locked_links_login_form_speaks_russian_on_the_player(
    settings, conn, library, player,
):
    set_setting(conn, OWNER, "ui_language", "ru")
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    form = visible_text(player.get(f"/s/{token}").text)

    assert has_cyrillic(form)
    for word in ("Login", "Password", "protected"):
        assert word not in form, word
