"""TECH-66 AC12: `docs/design.md` §13.2 and §11 describe the memory's Russian title and
description (CLAUDE.md: the design is the source of truth, its mermaid blocks included)."""

import re
from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"
FILM_LANGUAGE = ("film's language", "film language", "language of the film")


def _section(start: str, end: str) -> str:
    text = DESIGN.read_text(encoding="utf-8")
    assert start in text and end in text, (start, end)
    return text[text.index(start):text.index(end)]


def _blocks(section: str) -> list[str]:
    """Paragraphs and list items, each joined onto one line."""
    blocks = re.split(r"\n\s*\n|\n(?=- )", section)
    return [" ".join(block.split()).casefold() for block in blocks if block.strip()]


def _memory_section() -> str:
    return _section("## 11. Organize", "### 11.1 ")


def _persist_node() -> str:
    lines = [line for line in _memory_section().splitlines()
             if 'persist["' in line]
    assert len(lines) == 1, lines
    return lines[0].casefold()


def test_the_ui_language_section_shows_memory_text_in_the_films_language():
    blocks = _blocks(_section("### 13.2 UI language", "### 13.1 "))

    matching = [block for block in blocks
                if "memory title" in block and any(words in block for words in FILM_LANGUAGE)]

    assert matching, "§13.2 never says the film page shows the memory title in its language"


def test_the_memories_text_names_the_russian_title_and_description_the_build_writes():
    prose = re.sub(r"```mermaid.*?```", " ", _memory_section(), flags=re.DOTALL)

    matching = [block for block in _blocks(prose)
                if "russian" in block and "title" in block and "description" in block]

    assert matching, "§11 never names the Russian title and description of a memory"


def test_the_memory_flowchart_persist_step_names_the_russian_text():
    assert "russian" in _persist_node()
