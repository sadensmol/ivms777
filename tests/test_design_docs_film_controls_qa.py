"""TECH-74 AC8 — `docs/design.md` §11.1 *Controls* and §11.3 *Regenerate says so*, and the
`/feed/{key}` entry of `docs/ui.md`, describe the controls that leave the playing film
(CLAUDE.md: the design is the source of truth)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"

IDLE_TIME = re.compile(r"2\.5\s?(s\b|seconds?\b)")
HIDES = re.compile(r"\bhid(e|es|den|ing)\b")
LIT = re.compile(r"\blit\b")


def _between(text: str, start: str, end: str) -> str:
    at = text.index(start)
    return text[at : text.index(end, at + len(start))]


def _controls() -> str:
    film = _between((DOCS / "design.md").read_text(encoding="utf-8"), "### 11.1 ", "### 11.2 ")
    return _between(film, "**Controls.**", "\n\n")


def _regenerate_says_so() -> str:
    words = _between((DOCS / "design.md").read_text(encoding="utf-8"), "### 11.3 ", "## 12. ")
    return _between(words, "- **Regenerate says so.**", "\n\n")


def _feed_entry() -> str:
    return _between((DOCS / "ui.md").read_text(encoding="utf-8"), "- `/feed/{key}` —", "\n- `/")


def _described(text: str) -> dict[str, bool]:
    return {
        "idle time": bool(IDLE_TIME.search(text)),
        "hides": bool(HIDES.search(text)),
        "settings region": "settings region" in text,
        "pointer wakes": "pointer" in text.casefold(),
        "tab wakes": "Tab" in text,
        "exporting download": "exporting" in text and "Download" in text,
        "lit regenerate": bool(LIT.search(text)) and "Regenerate" in text,
    }


def test_the_design_controls_paragraph_describes_the_hidden_controls():
    described = _described(_controls())
    assert described == {name: True for name in described}


def test_the_ui_feed_entry_describes_the_hidden_controls():
    described = _described(_feed_entry())
    assert described == {name: True for name in described}


def test_the_regenerate_bullet_says_the_lit_button_shows_alone_during_playback():
    bullet = _regenerate_says_so()
    assert {
        "alone": "alone" in bullet,
        "playback": bool(re.search(r"\bplay(s|ing|back)\b", bullet)),
    } == {"alone": True, "playback": True}
