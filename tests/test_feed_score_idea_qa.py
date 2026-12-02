"""TECH-68 AC5 — what the idea asks of the music leads every score section brief, before
the measured mood (design §11.1)."""

from feed.mood import CALM, HIGH
from feed.score import plan_sections
from feed.signals import ShotSignal

ASKED = "Upbeat jazz piano trio, playful and bright."
PLAN = ((0, "solo piano opening"), (5, "strings swell"))
HINT = "warm ambient drone"


def sig(pid, **tags):
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"description {pid}",
                      place=None, tags=tags, scores={}, vector=None)


SIGNALS = ([sig(i, light="daylight", setting="cafe", occasion="birthday") for i in range(1, 6)]
           + [sig(i, season_weather="snow", light="low light") for i in range(6, 11)])
PASSAGES = [(float(i * 12), i) for i in range(10)]


def test_every_section_brief_starts_with_the_asked_music_before_the_measured_mood():
    without = plan_sections(SIGNALS, PASSAGES, runtime=120.0, energy=CALM)
    asked = plan_sections(SIGNALS, PASSAGES, runtime=120.0, energy=CALM, asked=ASKED)
    assert len(asked) == len(without) == 4
    for plain, led in zip(without, asked):
        assert led.brief.startswith(ASKED), led.brief
        assert plain.brief in led.brief


def test_the_asked_music_leads_the_storys_own_plan_and_is_trimmed():
    sections = plan_sections(SIGNALS, PASSAGES, runtime=120.0, energy=HIGH,
                             model_plan=PLAN, hint=HINT, asked=f"  {ASKED}  ")
    assert sections
    for section in sections:
        assert section.brief.startswith(ASKED), section.brief
    assert "solo piano opening" in sections[0].brief
    assert sections[0].brief.index(ASKED) < sections[0].brief.index("solo piano opening")
