"""TECH-85 AC10, AC12, AC15: the video model is catalog data (`models/catalog.py`,
design §4.1, §8.1) and the design describes server-side video (§11.2)."""

import inspect
import re
from pathlib import Path

import pytest

from config import Settings
from models import catalog
from modelsvc.governor import MemoryGovernor

REPO = Path(__file__).resolve().parents[1]
OFFERED = ("mac", "cloud")


def _headroom_mb() -> int:
    return inspect.signature(MemoryGovernor.__init__).parameters["headroom_mb"].default


def test_the_video_model_is_one_pinned_entry_with_its_size_cost_and_licence():
    assert len(catalog.VIDEO_MODELS) == 1
    entry = catalog.VIDEO_MODELS[0]

    assert isinstance(entry.source, catalog.HfSource)
    assert entry.source.repo
    assert entry.source.revision is not None
    assert re.fullmatch(r"[0-9a-f]{40}", entry.source.revision), entry.source.revision
    assert entry.size_mb > 0
    assert entry.cost_mb > 0
    assert entry.cost_measured is False
    assert set(entry.profiles) == set(OFFERED)
    assert entry.note and re.search(r"licen[cs]e", entry.note, re.IGNORECASE), entry.note


@pytest.mark.parametrize("profile", OFFERED)
def test_the_video_model_can_load_where_it_is_offered(profile):
    settings = Settings(profile=profile, data_dir=Path("/tmp/video-qa"))

    entry = catalog.video_model_for(profile)

    assert entry is not None
    assert entry is catalog.VIDEO_MODELS[0]
    assert entry.cost_mb + _headroom_mb() <= settings.ram_budget_mb


def test_the_jetson_has_no_video_model():
    assert catalog.video_model_for("mac") is not None

    assert catalog.video_model_for("jetson") is None


def test_the_design_describes_server_side_video_and_plan_34():
    design = re.sub(r"\s+", " ", (REPO / "docs" / "design.md").read_text(encoding="utf-8"))

    assert "/video/clip" in design
    assert "no ffmpeg and no server-side render" not in design.lower()
    assert list((REPO / "docs" / "plans").glob("34-*.md")), "plan 34 is missing"
