"""TECH-83 — `docs/design.md` §5.1 states the real per-section cap of `POST /music` and
the model's position limit (CLAUDE.md: the design is the source of truth)."""

from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"


def _music_item() -> str:
    text = DESIGN.read_text(encoding="utf-8")
    section = text[text.index("### 5.1 "):text.index("## 6. ")]
    start = section.index("- `POST /music`")
    return section[start:section.index("\n- `", start + 1)]


def test_the_music_item_names_the_40_s_cost_cap():
    assert "40 s" in _music_item()


def test_the_music_item_no_longer_names_a_30_s_cap():
    assert "30 s cost cap" not in _music_item().casefold()


def test_the_music_item_holds_each_section_inside_the_position_limit_lead_in_included():
    item = " ".join(_music_item().casefold().split())
    assert "position limit" in item
    assert "lead-in" in item or "lead in" in item
