"""TECH-68 — the story pass follows the film's idea (design §11.1 stage 3). The fake
records every prompt and tells the calls apart by the stage markers the other story tests
use."""

import json
import re

from feed.director import direct
from feed.signals import ShotSignal
from feed.story import write_story

# The one-day tell, and the tell of a film whose photographs are undated or over several days.
TELL_MARKS = ("ЧТО ЭТО ЗА ДЕНЬ", "WHAT THE DAY WAS", "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ", "WHAT THIS MEMORY IS")
# The story check reads the story before it is cut (§11.1); its answer is not asked for here.
REVIEW_MARKS = ("REVIEW THE STORY", "ПРОВЕРЬ РАССКАЗ")
EXPAND_MARKS = ("Допиши", "more sentences")
WEAVE_MARKS = ("ПРЕДЛОЖЕНИЕ", "SENTENCE:")
MATCH_MARKS = ("Which numbered photograph",)

IDEA = "grandma's 80th birthday, make it funny, jazz piano"
RU_IDEA = "юбилей бабушки, пусть будет смешно"
BRACED_IDEA = "Anna {title} {0} {notes}"
MUSIC_ASKED = "Upbeat jazz piano trio, playful and bright."
BLOCK_WORDS = ("plot", "angle", "tone")

PROSE = {
    "ru": ("Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
           "Было очень холодно, но город казался невероятно красивым. "
           "Мы гуляли допоздна и вернулись домой совершенно счастливыми."),
    "en": ("We got into Tbilisi late in the evening and went straight out. "
           "It was bitterly cold, and the whole city looked beautiful. "
           "We walked until midnight and came home very happy."),
}

DRESSED = {
    "script": [{"sentence": 1, "shot": 1, "voice": ""},
               {"sentence": 2, "shot": 2, "voice": ""},
               {"sentence": 3, "shot": 1, "voice": ""}],
    "narration": "",
    "narrator": "xenia",
    "cards": [{"sentence": 1, "text": "Golden light"}],
    "music_prompt": "warm ambient drone",
}


def stage(prompt: str) -> str:
    if prompt.startswith("Translate into"):
        return "translate"
    if any(mark in prompt for mark in REVIEW_MARKS):
        return "review"
    for name, marks in (("tell", TELL_MARKS), ("expand", EXPAND_MARKS),
                        ("weave", WEAVE_MARKS), ("match", MATCH_MARKS)):
        if any(mark in prompt for mark in marks):
            return name
    return "dress"


class FakeClient:
    """Answers every stage with a fixed reply and records each prompt and schema."""

    def __init__(self, prose: str, dressed: dict) -> None:
        self.prose = prose
        self.dressed = dressed
        self.calls: list[tuple[str, str, dict | None]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt, json_schema))
        if which in ("tell", "translate"):
            return json.dumps({"story": self.prose})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return json.dumps(self.dressed)

    def prompt_of(self, which: str) -> str:
        found = [prompt for name, prompt, _ in self.calls if name == which]
        assert found, f"no {which} call was made: {[name for name, _, _ in self.calls]}"
        return found[0]

    def schema_of(self, which: str) -> dict:
        found = [schema for name, _, schema in self.calls if name == which and schema]
        assert found, f"no {which} call carried a schema"
        return found[0]


def sig(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT = direct([sig(1), sig(2)])


def run(idea: str = "", language: str = "en", dressed: dict | None = None):
    client = FakeClient(PROSE.get(language, PROSE["en"]), dressed or DRESSED)
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language=language, idea=idea)
    return client, story


def block_words(prompt: str) -> set[str]:
    return {word for word in BLOCK_WORDS
            if re.search(rf"\b{word}\b", prompt, re.IGNORECASE)}


# --- AC4: the idea leads the telling and the dressing prompts --------------------------


def test_the_telling_prompt_carries_the_idea_as_the_plot_angle_and_tone():
    client, _ = run(IDEA)
    prompt = client.prompt_of("tell")
    assert IDEA in prompt
    assert block_words(prompt) == set(BLOCK_WORDS)


def test_the_dressing_prompt_carries_the_idea_as_the_plot_angle_and_tone():
    client, _ = run(IDEA)
    prompt = client.prompt_of("dress")
    assert IDEA in prompt
    assert block_words(prompt) == set(BLOCK_WORDS)


def test_the_idea_block_is_there_only_when_there_is_an_idea():
    with_idea, _ = run(IDEA)
    without, _ = run("")
    for which in ("tell", "dress"):
        assert block_words(with_idea.prompt_of(which)) == set(BLOCK_WORDS), which
        assert block_words(without.prompt_of(which)) == set(), which


def test_the_russian_telling_prompt_carries_the_idea():
    client, story = run(RU_IDEA, language="ru")
    assert RU_IDEA in client.prompt_of("tell")
    assert RU_IDEA in client.prompt_of("dress")
    assert story.narration


def test_an_idea_with_braces_is_carried_as_written():
    client, story = run(BRACED_IDEA)
    assert BRACED_IDEA in client.prompt_of("tell")
    assert BRACED_IDEA in client.prompt_of("dress")
    assert story.narration


# --- AC5: the story pass returns what the idea asks of the music -----------------------


def test_the_dressing_answer_asks_for_music_asked():
    client, _ = run(IDEA)
    assert "music_asked" in client.prompt_of("dress")
    assert "music_asked" in client.schema_of("dress").get("properties", {})


def test_music_asked_is_read_from_the_dressing_answer():
    _, story = run(IDEA, dressed=DRESSED | {"music_asked": MUSIC_ASKED})
    assert story.music_asked == MUSIC_ASKED
    assert story.music_prompt == "warm ambient drone"
