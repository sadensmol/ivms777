"""TECH-39 — the story is told in the first person, by someone who lived the moment
(design §11.1 stage 3). The fake records every prompt and tells the calls apart by the
stage markers the other story tests use."""

import json

import pytest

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

FIRST_PERSON = {"en": "in the first person", "ru": "от первого лица"}
THIRD_PERSON = {"en": "third person", "ru": "третьем лице"}
TELLER = {"en": "Anna", "ru": "Аня"}

PROSE = {
    "ru": ("Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
           "Было очень холодно, но город казался невероятно красивым. "
           "Мы гуляли допоздна и вернулись домой совершенно счастливыми."),
    "en": ("We got into Tbilisi late in the evening and went straight out. "
           "It was bitterly cold, and the whole city looked beautiful. "
           "We walked until midnight and came home very happy."),
}
SHORT_PROSE = {"ru": "Было темно.", "en": "It was dark."}
EN_NOTE = "  [at 0:14, about 66% of the way through] her eyes were red in the mirror"

GOOD = json.dumps({
    "script": [{"sentence": 1, "shot": 1, "voice": ""},
               {"sentence": 2, "shot": 2, "voice": ""},
               {"sentence": 3, "shot": 1, "voice": ""}],
    "narration": "",
    "narrator": "xenia",
    "cards": [{"sentence": 1, "text": "Golden light"}],
    "music_prompt": "warm ambient drone",
})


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
    """Answers every stage with a fixed reply and records each prompt."""

    def __init__(self, prose: str) -> None:
        self.prose = prose
        self.calls: list[tuple[str, str]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt))
        if which in ("tell", "translate"):
            return json.dumps({"story": self.prose})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return GOOD

    def prompt_of(self, which: str) -> str:
        found = [prompt for name, prompt in self.calls if name == which]
        assert found, f"no {which} call was made: {[name for name, _ in self.calls]}"
        return found[0]


def sig(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT = direct([sig(1), sig(2)])


def tell_prompt(language: str, teller: str = "") -> str:
    client = FakeClient(PROSE.get(language, PROSE["en"]))
    write_story(client, "gemma", title="T", description="D", edit=EDIT,
                language=language, teller=teller)
    return client.prompt_of("tell")


def expand_prompt(language: str, teller: str = "") -> str:
    client = FakeClient(SHORT_PROSE[language])
    write_story(client, "gemma", title="T", description="D", edit=EDIT,
                language=language, photos=["Two friends by the sea."], teller=teller)
    return client.prompt_of("expand")


# --- AC1: the story instruction asks for the first person ------------------------------


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_story_instruction_asks_for_the_first_person(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    assert "SOMEONE ELSE'S" not in prompt
    assert "ЧУЖОЕ" not in prompt


def test_a_language_without_its_own_instruction_gets_the_first_person_default():
    prompt = tell_prompt("de")
    assert "WHAT THE DAY WAS" in prompt
    assert FIRST_PERSON["en"] in prompt
    assert "SOMEONE ELSE'S" not in prompt


# --- AC2: a named teller, or an unnamed "I" --------------------------------------------


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_teller_is_named_and_never_spoken_of_in_the_third_person(language):
    prompt = tell_prompt(language, teller=TELLER[language])
    assert TELLER[language] in prompt
    assert THIRD_PERSON[language] in prompt
    assert FIRST_PERSON[language] in prompt


@pytest.mark.parametrize("language", ["en", "ru"])
def test_without_a_teller_the_first_person_stays_unnamed(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    assert THIRD_PERSON[language] not in prompt


def test_a_teller_name_with_braces_is_carried_as_written():
    client = FakeClient(PROSE["en"])
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="en", teller="Anna {title} {0}")
    assert "Anna {title} {0}" in client.prompt_of("tell")
    assert story.narration


# --- AC5: the follow-ups keep the same first-person voice ------------------------------


@pytest.mark.parametrize("language", ["en", "ru"])
def test_write_more_continues_in_the_tellers_first_person(language):
    prompt = expand_prompt(language, teller=TELLER[language])
    assert FIRST_PERSON[language] in prompt
    assert TELLER[language] in prompt


@pytest.mark.parametrize("language", ["en", "ru"])
def test_write_more_without_a_teller_still_asks_for_the_first_person(language):
    prompt = expand_prompt(language)
    assert FIRST_PERSON[language] in prompt


def test_the_english_note_rewrite_asks_for_the_first_person():
    client = FakeClient(PROSE["en"])
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="en",
                notes=EN_NOTE)
    assert FIRST_PERSON["en"] in client.prompt_of("weave")


# --- AC6: the rules the instruction already had stay -----------------------------------

KEPT_RULES = {
    "en": ("a beginning, a middle and an end", "not photo captions",
           "never describe the frames", "never recite the labels",
           "add nothing that is not here"),
    "ru": ("рассказ, а не подписи к фото", "начало, середина и конец",
           "не описывай кадры", "не перечисляй метки", "не добавляй того, чего здесь нет"),
}


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_first_person_instruction_keeps_the_story_rules(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    folded = prompt.casefold()
    for rule in KEPT_RULES[language]:
        assert rule in folded, rule


def test_the_russian_instruction_with_a_teller_keeps_the_rules_and_no_english_word():
    prompt = tell_prompt("ru", teller=TELLER["ru"])
    assert FIRST_PERSON["ru"] in prompt and TELLER["ru"] in prompt
    folded = prompt.casefold()
    for rule in KEPT_RULES["ru"]:
        assert rule in folded, rule
    assert "photograph" not in folded
