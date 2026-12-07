"""TECH-86 AC12: `docs/design.md` and `docs/ui.md` describe the nickname and the
photographs taking turns (CLAUDE.md: the design is the source of truth)."""

from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_the_design_and_ui_docs_describe_the_change():
    design = (DOCS / "design.md").read_text(encoding="utf-8")
    ui = (DOCS / "ui.md").read_text(encoding="utf-8")

    assert "Votes stand" not in design
    assert "one day's photographs" not in design
    assert "nickname" in design
    assert "nickname" in ui
