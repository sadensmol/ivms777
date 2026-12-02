"""TECH-68 AC12 — `docs/design.md` describes the film's idea in §6 and §11.1, its film
mermaid included (CLAUDE.md: the design is the source of truth)."""

from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"


def _text() -> str:
    return DESIGN.read_text(encoding="utf-8")


def _section(start: str, end: str) -> str:
    text = _text()
    return text[text.index(start):text.index(end)]


def _film_mermaid() -> str:
    film = _section("### 11.1 ", "### 11.2 ")
    start = film.index("```mermaid")
    return film[start:film.index("```", start + len("```mermaid"))]


def _node(name: str) -> str:
    lines = [line for line in _film_mermaid().splitlines()
             if line.strip().startswith(f'{name}["')]
    assert len(lines) == 1, (name, lines)
    return lines[0]


def test_the_data_model_names_the_memory_ideas_table():
    assert "`memory_ideas`" in _section("## 6. Data model", "## 6.1 ")


def test_the_film_section_names_the_idea_and_music_asked():
    film = _section("### 11.1 ", "### 11.2 ")
    assert "music_asked" in film
    assert "memory_ideas" in film


def test_the_film_mermaid_story_and_conductor_boxes_read_the_idea():
    assert "idea" in _node("story").casefold()
    assert "idea" in _node("cond").casefold()
