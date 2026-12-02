"""TECH-75 AC12: the design, the UI doc, the memories doc and a new plan describe the delete
of a memory or a tribute (CLAUDE.md: the design is the source of truth, its mermaid blocks
included)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DESIGN = DOCS / "design.md"
# The design already says a tribute keeps its name "when the person is deleted" and that a
# retold tribute survives "a person deleted since": neither is about deleting a memory.
PERSON_DELETED = ("the person is deleted", "a person deleted since")


def _section(text: str, start: str, end: str) -> str:
    first = text.index(start)
    return text[first:text.index(end, first)]


def _design(start: str, end: str) -> str:
    return _section(DESIGN.read_text(encoding="utf-8"), start, end)


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).casefold()
    for phrase in PERSON_DELETED:
        flat = flat.replace(phrase, "")
    return re.split(r"(?<=[.!?])\s+", flat)


def _says(text: str, *words: str) -> bool:
    return any(all(word in sentence for word in words) for sentence in _sentences(text))


def test_the_data_model_says_a_memory_can_be_deleted():
    section = _design("## 6. ", "## 6.1 ")
    start = section.index("**`groups` / `group_photos`**")
    bullet = section[start:section.index("\n- **", start + 1)]
    assert _says(bullet, "delet")


def test_section_11_describes_the_delete_in_its_text_and_its_flowchart():
    section = _design("## 11. ", "### 11.1 ")
    start = section.index("```mermaid")
    end = section.index("```", start + len("```mermaid"))
    flowchart, prose = section[start:end], section[:start] + section[end:]
    assert "delet" in flowchart.casefold()
    assert _says(prose, "delet", "tribute")
    assert _says(prose, "delet", "rebuild")


def test_the_ui_section_and_the_ui_doc_describe_the_delete_control():
    assert _says(_design("## 13. ", "### 13.2 "), "delet", "confirm")
    ui = (DOCS / "ui.md").read_text(encoding="utf-8").casefold()
    assert "delete memory" in ui
    assert "delete tribute" in ui


def test_the_memories_doc_says_what_a_delete_means_for_a_rebuild():
    text = (DOCS / "memories.md").read_text(encoding="utf-8")
    assert _says(_section(text, "## Cost and rebuild", "## Playing a memory"), "delet")


def test_the_delete_has_its_plan():
    assert (DOCS / "plans" / "33-delete-memory.md").is_file()
