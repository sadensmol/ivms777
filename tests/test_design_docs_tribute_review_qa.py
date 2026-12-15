"""TECH-89 AC13: the design, the memories doc and a new plan describe the tribute review
flow, and no longer say "one tribute per person" (CLAUDE.md: the design is the source of
truth, its mermaid blocks included)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DESIGN = DOCS / "design.md"
REVIEW_URL = "/organize/tributes/new"


def _section(start: str, end: str) -> str:
    text = DESIGN.read_text(encoding="utf-8")
    first = text.index(start)
    return text[first:text.index(end, first)]


def _flowchart(section: str) -> str:
    start = section.index("```mermaid")
    return section[start:section.index("```", start + len("```mermaid"))]


def test_section_11_describes_the_review_page_and_suggestions_and_several_tributes():
    section = _section("## 11. ", "### 11.1 ").casefold()

    assert "one tribute per person" not in section
    assert "review page" in section
    assert "suggest" in section


def test_the_section_11_flowchart_has_the_review_and_suggestion_steps():
    flowchart = _flowchart(_section("## 11. ", "### 11.1 ")).casefold()

    assert "review" in flowchart
    assert "suggest" in flowchart


def test_the_data_model_names_the_tributes_prompt():
    section = _section("## 6. ", "## 6.1 ")

    assert re.search(r"(?<!\w)prompt(?!\w)", section)


def test_the_ui_section_names_the_review_page():
    assert REVIEW_URL in _section("## 13. ", "### 13.2 ")


def test_the_memories_doc_and_plan_36_describe_the_new_flow():
    memories = (DOCS / "memories.md").read_text(encoding="utf-8").casefold()

    assert "picks the person's photos again" not in memories
    assert (DOCS / "plans" / "36-tribute-review.md").is_file()
