"""The docs describe the faces layer of the photo page (CLAUDE.md: `docs/design.md` is the source
of truth): design §13 and the UI doc name its toggle and its Add to person form, and the work
has its plan snapshot."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _entry(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


def _assert_describes_the_layer(entry: str) -> None:
    lowered = entry.casefold()
    assert "faces layer" in lowered
    assert "faces (n)" in lowered
    assert "add to person" in lowered
    assert "/photo/{id}/faces" in entry


def test_design_section_13_describes_the_faces_layer_of_the_photo_page():
    design = (REPO_ROOT / "docs/design.md").read_text(encoding="utf-8")
    ui_section = _entry(design, "## 13. UI", "### 13.1 ")

    _assert_describes_the_layer(_entry(ui_section, "- **`/photo/{id}`**", "- **`/organize`**"))


def test_the_ui_doc_describes_the_faces_layer_of_the_photo_page():
    ui = (REPO_ROOT / "docs/ui.md").read_text(encoding="utf-8")

    _assert_describes_the_layer(_entry(ui, "- `/photo/{id}`", "- `/organize`"))


def test_the_faces_layer_has_its_plan_snapshot():
    assert (REPO_ROOT / "docs/plans/30-photo-faces-layer.md").is_file()
