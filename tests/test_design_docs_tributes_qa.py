"""TECH-67 AC12: the design, the memories doc and a new plan describe tributes (CLAUDE.md:
the design is the source of truth, its mermaid blocks included)."""

from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DESIGN = DOCS / "design.md"


def _section(start: str, end: str) -> str:
    text = DESIGN.read_text(encoding="utf-8")
    first = text.index(start)
    return text[first:text.index(end, first)]


def _memories_section() -> str:
    return _section("## 11. ", "### 11.1 ")


def test_the_data_model_stores_a_tribute_with_its_person():
    section = _section("## 6. ", "## 6.1 ").casefold()
    assert "tribute" in section
    assert "person_id" in section


def test_section_11_describes_tributes_and_its_flowchart_has_the_tribute_branch():
    section = _memories_section()
    assert "tribute" in section.casefold()
    start = section.index("```mermaid")
    flowchart = section[start:section.index("```", start + len("```mermaid"))]
    assert "tribute" in flowchart.casefold()


def test_the_film_and_ui_sections_describe_tributes():
    assert "tribute" in _section("### 11.1 ", "### 11.2 ").casefold()
    assert "tributes" in _section("## 13. ", "### 13.2 ").casefold()


def test_the_memories_doc_and_the_plan_describe_tributes():
    assert "tribute" in (DOCS / "memories.md").read_text(encoding="utf-8").casefold()
    assert (DOCS / "plans" / "32-tributes.md").is_file()
