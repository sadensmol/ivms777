"""TECH-82 AC9 — design §11.1 says every film plays its photographs in capture-time order
and never goes back in time, and drops the rules that let it."""

from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent / "docs" / "design.md"


def _film_section() -> str:
    text = DESIGN.read_text(encoding="utf-8")
    section = text.split("### 11.1 ", 1)[1].split("### 11.2 ", 1)[0]
    return " ".join(section.replace("-", " ").split()).lower()


def test_the_film_section_says_films_play_in_capture_time_order_and_never_go_back():
    section = _film_section()

    assert "capture time order" in section
    assert "never goes back in time" in section


def test_the_film_section_drops_votes_stand_and_the_allowed_return():
    section = _film_section()

    assert "votes stand" not in section
    assert "always allowed" not in section
    assert "the photo order belongs to the memory" not in section
