"""TECH-86 AC10: a film whose photographs are not all on one calendar day, or are undated,
is never told as one day: its prompts state the span and date each photograph line
(design §11.1)."""

import pytest

from feed.build import build_presentation
from feed.signals import span
from feed.story import write_story
from storage.local import LocalStorage
from tests.tech86_qa.support import (
    ONE_DAY_TELL_MARKS,
    OWNER,
    SpanModels,
    StoryClient,
    add_memory,
    edit_of,
    photo_line,
    sig,
    told,
)

FIRST_DATE, MIDDLE_DATE, LAST_DATE = "2019-06-01", "2021-01-09", "2024-08-15"
YEARS = {1: f"{FIRST_DATE}T10:00:00", 2: f"{MIDDLE_DATE}T12:00:00", 3: f"{LAST_DATE}T18:00:00"}
UNDATED = {1: None, 2: None, 3: None}
ONE_DAY_WORDS = (
    "one day's photographs",
    "WHAT THE DAY WAS",
    "in the order of the day",
    "одного дня",
    "ЧТО ЭТО ЗА ДЕНЬ",
    "по порядку дня",
)
EXPAND_ONE_DAY_WORDS = ("a film about this day", "про этот день", "ABOUT THE DAY", "ПРО ЭТОТ ДЕНЬ")


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def test_the_span_of_photographs_over_years_names_the_first_and_last_date():
    text = span([sig(1, YEARS[1]), sig(2, YEARS[2]), sig(3, YEARS[3])])

    assert FIRST_DATE in text and LAST_DATE in text


def test_undated_photographs_have_a_span():
    assert span([sig(1), sig(2)]) != ""


def test_a_dated_photograph_line_starts_with_its_date():
    assert sig(1, YEARS[1]).story_line(dated=True).startswith(FIRST_DATE)


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_film_over_years_is_never_told_as_one_day(conn, audio, language):
    group = add_memory(conn, YEARS)
    models = SpanModels()

    build_presentation(conn, models, audio, OWNER, group, language=language)

    prompt = told(models)
    assert not [words for words in ONE_DAY_WORDS if words in prompt]
    assert FIRST_DATE in prompt and LAST_DATE in prompt
    assert photo_line(prompt, 1).startswith(f"1. {FIRST_DATE}")
    assert photo_line(prompt, 3).startswith(f"3. {LAST_DATE}")


def test_an_undated_film_is_never_told_as_one_day(conn, audio):
    group = add_memory(conn, UNDATED)
    models = SpanModels()

    build_presentation(conn, models, audio, OWNER, group)

    prompt = told(models)
    assert not [mark for mark in ONE_DAY_TELL_MARKS if mark in prompt]


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_follow_up_of_a_film_over_years_is_not_about_one_day(language):
    client = StoryClient(prose="Мы приехали." if language == "ru" else "We arrived.")
    years = span([sig(1, YEARS[1]), sig(3, YEARS[3])])

    write_story(
        client, "gemma", title="T", description="D", edit=edit_of(5), language=language, span=years
    )

    expands = client.staged("expand")
    assert expands
    assert not [words for words in EXPAND_ONE_DAY_WORDS if words in expands[0]]
    assert FIRST_DATE in expands[0] and LAST_DATE in expands[0]
