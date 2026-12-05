"""AC9: the design and the data model describe near-duplicates (TECH-73)."""

from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_the_design_and_the_data_model_describe_near_duplicates():
    design = (DOCS / "design.md").read_text(encoding="utf-8")
    data_model = (DOCS / "data-model.md").read_text(encoding="utf-8")

    for text in (design, data_model):
        assert "duplicate_of" in text
        assert "photo_removals" in text
    assert "ctx=duplicates:" in design
