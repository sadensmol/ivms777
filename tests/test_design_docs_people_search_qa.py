"""TECH-63 QA: the docs describe search, filters and chat by person as built (AC13)."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN = REPO_ROOT / "docs" / "design.md"
ROADMAP = REPO_ROOT / "docs" / "roadmap.md"
PLAN = REPO_ROOT / "docs" / "plans" / "31-search-filter-chat-by-person.md"


def _design() -> str:
    return DESIGN.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The text from a heading line up to the next heading of any level."""
    start = text.index(f"\n{heading}\n")
    following = re.search(r"\n#{2,3} ", text[start + len(heading) + 2:])
    end = start + len(heading) + 2 + following.start() if following else len(text)
    return text[start:end]


def _mermaid_after(text: str, marker: str) -> str:
    start = text.index("```mermaid", text.index(marker))
    return text[start:text.index("```", start + len("```mermaid"))]


def test_person_search_is_no_longer_a_non_goal():
    non_goals = _section(_design(), "## 2. Non-goals (v1)")

    assert "by person" not in non_goals.lower()


def test_the_retriever_and_chat_diagrams_show_the_person_step():
    design = _design()

    assert "person" in _mermaid_after(design, "**Retriever core flow.**").lower()
    assert "person" in _mermaid_after(design, "**Agentic RAG flow.**").lower()


def test_the_planner_and_library_sections_describe_the_person_match_and_filter():
    design = _design()
    library_entry = design[design.index("- **`/library`**"):]
    library_entry = library_entry[:library_entry.index("\n- **`", 1)]

    assert "person" in _section(design, "### 9.1 Query planner").lower()
    assert "person" in _section(design, "## 10. Ask-your-library chat").lower()
    assert "people" in library_entry.lower()


def test_the_repo_plan_exists_and_the_roadmap_marks_the_slice_done():
    roadmap = ROADMAP.read_text(encoding="utf-8")

    assert PLAN.is_file()
    assert "Still future: search, library filters and chat answers by person" not in roadmap
    assert "plan 31" in roadmap
