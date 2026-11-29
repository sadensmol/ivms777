"""TECH-39 — `docs/design.md` §11.1 describes the first-person teller (CLAUDE.md: the
design is the source of truth, its mermaid blocks included)."""

from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"


def _film_section() -> str:
    text = DESIGN.read_text(encoding="utf-8")
    return text[text.index("### 11.1 "):text.index("### 11.2 ")]


def _story_stage() -> str:
    section = _film_section()
    start = section.index("3. **Story**")
    return section[start:section.index("4. **Audio**", start)]


def _story_node() -> str:
    lines = [line for line in _film_section().splitlines()
             if line.strip().startswith('story["3 · Story')]
    assert len(lines) == 1, lines
    return lines[0]


def test_the_story_stage_names_the_first_person_teller():
    stage = _story_stage().casefold()
    assert "first person" in stage
    assert "teller" in stage


def test_the_story_stage_makes_the_chosen_saved_voices_person_the_teller():
    stage = _story_stage().casefold()
    assert "saved voice" in stage
    assert "teller" in stage


def test_the_story_stage_puts_the_people_on_the_photograph_lines():
    stage = _story_stage().casefold()
    assert "people" in stage


def test_the_flowchart_story_box_names_the_first_person_teller():
    node = _story_node().casefold()
    assert "first person" in node
    assert "teller" in node
    assert "people named" in node
