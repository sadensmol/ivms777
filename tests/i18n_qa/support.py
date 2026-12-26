"""Shared constants and page readers of the UI-language QA tests (TECH-41)."""

import re

from db.settings import set_setting

OWNER = 1
SETTING_KEY = "ui_language"
NAV_LABELS = ("Upload", "Library", "Chat", "Organize", "People", "Voices")

_CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def has_cyrillic(text: str) -> bool:
    return _CYRILLIC.search(text) is not None


def store_language(client, language: str) -> None:
    """Store the owner's UI language directly, the way the route stores it."""
    set_setting(client.app.state.context.conn, OWNER, SETTING_KEY, language)


def html_lang(body: str) -> str | None:
    found = re.search(r"<html\b[^>]*\blang=\"([^\"]*)\"", body)
    return found.group(1) if found else None


def nav(body: str) -> str:
    start = body.find('<nav class="nav"')
    assert start != -1, "the page has no top panel"
    return body[start:body.index("</nav>", start)]


def nav_link_texts(body: str) -> list[str]:
    return [text.strip() for text in re.findall(r"<a\b[^>]*>(.*?)</a>", nav(body), re.DOTALL)]


def main(body: str) -> str:
    start = body.find("<main")
    assert start != -1, "the page has no <main>"
    return body[start:body.index("</main>", start)]


def visible_text(html: str) -> str:
    without_scripts = re.sub(r"<script\b.*?</script>", " ", html, flags=re.DOTALL)
    return re.sub(r"<[^>]+>", " ", without_scripts)
