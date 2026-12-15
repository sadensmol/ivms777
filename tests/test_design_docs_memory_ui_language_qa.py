"""TECH-70 AC11: `docs/design.md` §11 and §13.2 say that the memory cards, the photo
header and the chat card show the memory text in the interface language, English as the
fallback, and that the chat index and the stage-2 plan stay English (CLAUDE.md: the
design is the source of truth, its mermaid blocks included)."""

import re
from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"
INTERFACE_LANGUAGE = ("interface language", "ui language")
CHAT_INDEX = ("memory_fts", "chat memory search", "chat index", "chat search index")


def _section(start: str, end: str) -> str:
    text = DESIGN.read_text(encoding="utf-8")
    assert start in text and end in text, (start, end)
    return text[text.index(start):text.index(end)]


def _blocks(section: str) -> list[str]:
    """Paragraphs and list items of the prose, each joined onto one line."""
    prose = re.sub(r"```mermaid.*?```", " ", section, flags=re.DOTALL)
    blocks = re.split(r"\n\s*\n|\n(?=- )", prose)
    return [" ".join(block.split()).casefold() for block in blocks if block.strip()]


def _names_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _memory_section() -> str:
    return _section("## 11. Organize", "### 11.1 ")


def _ui_language_section() -> str:
    return _section("### 13.2 UI language", "### 13.1 ")


def test_the_ui_language_section_shows_memory_cards_in_the_interface_language():
    blocks = _blocks(_ui_language_section())

    cards = [b for b in blocks if "memory" in b and _names_any(b, ("grid", "card"))
             and _names_any(b, INTERFACE_LANGUAGE) and "english" in b]
    index = [b for b in blocks if _names_any(b, CHAT_INDEX) and "english" in b]
    plan = [b for b in blocks if "stage-2 plan" in b and "english" in b]

    assert cards, ("§13.2 never says the memory cards follow the interface language,"
                   " English as the fallback")
    assert index, "§13.2 never says the chat memory index stays English"
    assert plan, "§13.2 never says the stage-2 plan stays English"


def test_the_memories_text_shows_the_cards_in_the_interface_language():
    blocks = _blocks(_memory_section())

    matching = [b for b in blocks if _names_any(b, ("grid", "card"))
                and _names_any(b, INTERFACE_LANGUAGE)]

    assert matching, "§11 never says the memory cards follow the interface language"


def test_the_memory_flowchart_grid_step_names_the_language():
    lines = [line for line in _memory_section().splitlines() if ' ui["' in line]

    assert len(lines) == 1, lines
    assert "language" in lines[0].casefold()
