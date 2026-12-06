"""TECH-90 AC15: the docs describe the person collection `ctx=person:<id>`, the face viewer
and the hidden face, and the plan snapshot exists."""

from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
PLAN = DOCS / "plans" / "36-person-photos-and-face-viewer.md"


def _flat(text: str) -> str:
    return " ".join(text.split()).lower()


def _between(text: str, start: str, end: str) -> str:
    assert start in text, f"no {start!r}"
    section = text.split(start, 1)[1]
    return _flat(section.split(end, 1)[0])


def test_the_design_names_the_person_ctx_the_face_viewer_and_the_hidden_face():
    design = (DOCS / "design.md").read_text(encoding="utf-8")

    data_model = _between(design, "## 6. Data model", "## 6.1 ")
    ui = _between(design, "## 13. UI", "## 14. ")
    navigation = _between(design, "### 13.1 ", "## 14. ")

    assert "dismissed" in data_model
    assert "ctx=person:" in ui and "face viewer" in ui
    assert "ctx=person:" in navigation and "face viewer" in navigation


def test_the_ui_and_data_model_docs_and_the_plan_snapshot_match():
    ui = _flat((DOCS / "ui.md").read_text(encoding="utf-8"))
    data_model = (DOCS / "data-model.md").read_text(encoding="utf-8")

    faces_table = _between(data_model, "\nfaces (", ");")

    assert "ctx=person:" in ui and "face viewer" in ui
    assert "/faces/face/{face_id}/link" in ui and "/faces/face/{face_id}/delete" in ui
    assert "dismissed" in faces_table
    assert PLAN.is_file()
