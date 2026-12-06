"""TECH-76 AC10: the design, the data model and the UI docs describe "me" and relations,
and a plan records this unit of work (CLAUDE.md: the design is the source of truth, its
mermaid blocks included)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DESIGN = DOCS / "design.md"


def _section(start: str, end: str) -> str:
    text = DESIGN.read_text(encoding="utf-8")
    first = text.index(start)
    return text[first:text.index(end, first)]


def _doc(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8").casefold()


def test_the_data_model_stores_who_a_person_is_to_me():
    section = _section("## 6. ", "## 6.1 ").casefold()
    assert "relation" in section
    assert "wife" in section
    assert "relation" in _doc("data-model.md")


def test_section_11_tells_the_tribute_about_me_in_the_first_person():
    paragraphs = _section("## 11. ", "### 11.1 ").casefold().split("\n\n")
    assert any("tribute" in p and "first person" in p and re.search(r"\bme\b", p)
               for p in paragraphs)


def test_the_film_section_records_the_teller_who_is_me_and_the_relation_labels():
    section = _section("### 11.1 ", "### 11.2 ")
    assert "teller_is_me" in section
    assert "(my wife)" in section


def test_the_flowchart_story_box_names_the_relations():
    nodes = [line for line in _section("### 11.1 ", "### 11.2 ").splitlines()
             if line.strip().startswith('story["3 · Story')]
    assert len(nodes) == 1, nodes
    assert "relation" in nodes[0].casefold()


def test_the_ui_docs_describe_the_relation_on_the_person_page():
    assert "relation" in _section("## 13. ", "### 13.2 ").casefold()
    assert "/people/{id}/relation" in _doc("ui.md")


def test_the_plan_of_this_work_exists():
    assert (DOCS / "plans" / "33-me-and-relations.md").is_file()
