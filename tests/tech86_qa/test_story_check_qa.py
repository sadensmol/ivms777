"""TECH-86 AC7, AC8, AC9, AC11: each new story is checked (repeated word runs, one-day
claims in a longer film, one review call) and rewritten at most twice; a broken check never
breaks the film; a follow-up sentence with a problem is dropped (design §11.1)."""

import json

import pytest

from feed.build import build_presentation
from feed.signals import span
from feed.story import MAX_REWRITES, story_problems, write_story
from storage.local import LocalStorage
from tests.tech86_qa.support import (
    BAD_PROSE,
    ONE_DAY_CLAIM,
    ONE_DAY_PROSE,
    OWNER,
    REPEATED_RUN,
    REVIEW_OK,
    StoryClient,
    add_memory,
    edit_of,
    sig,
)
from tests.test_feed_build import FakeModels

FIRST_DATE, LAST_DATE = "2019-06-01", "2024-08-15"
REVIEW_PROBLEM = "Сюжет обрывается на середине"
ENGLISH_STORY = (
    "We walked the old streets until late and laughed the whole way. "
    "Nobody wanted the evening to end at all."
)
GOOD_TAIL = "Потом мы долго шли домой по тихим улицам и почти не говорили."
FACT = "Три друга стоят у фонтана на площади"
ONE_DAY_SHOTS = {1: "2025-07-12T11:00:00", 2: "2025-07-12T12:00:00", 3: "2025-07-12T13:00:00"}


def years_span() -> str:
    return span([sig(1, f"{FIRST_DATE}T10:00:00"), sig(2, f"{LAST_DATE}T18:00:00")])


def tell(client: StoryClient, *, span_text: str = "", photos: int = 2):
    return write_story(
        client,
        "gemma",
        title="Вечер",
        description="Тёплый вечер.",
        edit=edit_of(photos),
        language="ru",
        span=span_text,
        photos=[f"{FACT} {pid}" for pid in range(1, photos + 1)],
    )


# --- AC7: the deterministic check -------------------------------------------------------


def test_a_sentence_repeating_a_run_of_words_is_a_problem():
    assert story_problems(REPEATED_RUN, "ru")


@pytest.mark.parametrize(
    ("text", "language"),
    [
        pytest.param("Рядом с кем-то, а РЯДОМ С КЕМ-ТО!", "ru", id="case-and-punctuation"),
        pytest.param("We sat by the fire and by the fire we stayed.", "en", id="english"),
    ],
)
def test_a_repeated_run_is_found_whatever_its_case_and_punctuation(text, language):
    assert story_problems(text, language)


# --- AC7: check, review and rewrite -----------------------------------------------------


def test_a_story_with_a_repeated_run_is_rewritten_from_the_draft_and_its_problems():
    client = StoryClient(prose=BAD_PROSE)

    story = tell(client)

    rewrites = client.staged("rewrite")
    assert len(rewrites) == 1
    assert REPEATED_RUN in rewrites[0]
    assert story.review and story.review[0]
    assert all(problem in rewrites[0] for problem in story.review[0])
    assert "Денис рассказывал истории" in story.narration
    assert "рядом с кем-то, а рядом с кем-то" not in story.narration


def test_a_problem_the_review_call_finds_is_rewritten():
    client = StoryClient(
        reviews=(
            json.dumps({"ok": False, "problems": [REVIEW_PROBLEM]}, ensure_ascii=False),
            REVIEW_OK,
        )
    )

    story = tell(client)

    assert len(client.staged("review")) >= 1
    rewrites = client.staged("rewrite")
    assert len(rewrites) == 1
    assert REVIEW_PROBLEM in rewrites[0]
    assert "Мы приехали в Тбилиси" in rewrites[0]
    assert "Денис рассказывал истории" in story.narration


def test_a_story_is_rewritten_at_most_twice():
    client = StoryClient(
        prose=BAD_PROSE, rewrites=(json.dumps({"story": BAD_PROSE}, ensure_ascii=False),)
    )

    story = tell(client)

    assert MAX_REWRITES == 2
    assert len(client.staged("rewrite")) == MAX_REWRITES
    assert story.narration


def test_one_review_call_reads_the_story_with_its_facts():
    client = StoryClient()

    tell(client)

    reviews = client.staged("review")
    assert len(reviews) == 1
    assert "Мы приехали в Тбилиси" in reviews[0]
    assert FACT in reviews[0]


def test_the_film_records_the_story_check(conn, tmp_path):
    group = add_memory(conn, ONE_DAY_SHOTS)

    result = build_presentation(conn, FakeModels(), LocalStorage(tmp_path / "audio"), OWNER, group)

    assert "review" in result.decisions["story"]


# --- AC8: the check never breaks a film -------------------------------------------------


def test_a_story_the_review_finds_no_problem_in_is_kept():
    client = StoryClient()

    story = tell(client)

    assert client.staged("review")
    assert client.staged("rewrite") == []
    assert "Мы приехали в Тбилиси" in story.narration


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("the server went away"), id="raised"),
        pytest.param("this is not json", id="unparsable"),
        pytest.param('{"problems": "none"}', id="wrong-shape"),
    ],
)
def test_a_failed_or_unusable_review_is_no_problem(reply):
    client = StoryClient(reviews=(reply,))

    story = tell(client)

    assert client.staged("review")
    assert client.staged("rewrite") == []
    assert "Мы приехали в Тбилиси" in story.narration


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("the server went away"), id="raised"),
        pytest.param(json.dumps({"story": ""}), id="empty"),
        pytest.param(json.dumps({"story": ENGLISH_STORY}), id="wrong-language"),
        pytest.param("this is not json", id="unparsable"),
    ],
)
def test_a_failed_rewrite_keeps_the_draft(reply):
    client = StoryClient(prose=BAD_PROSE, rewrites=(reply,))

    story = tell(client)

    assert client.staged("rewrite")
    assert "Мы гуляли допоздна" in story.narration
    assert "We walked the old streets" not in story.narration


# --- AC9: follow-up sentences -----------------------------------------------------------


def test_a_follow_up_sentence_with_a_repeated_run_is_dropped():
    client = StoryClient(prose="Мы приехали.", extra=f"{REPEATED_RUN} {GOOD_TAIL}")

    story = tell(client, photos=5)

    assert client.staged("expand")
    assert "рядом с кем-то, а рядом с кем-то" not in story.narration
    assert GOOD_TAIL in story.narration


def test_a_follow_up_one_day_claim_in_a_longer_film_is_dropped():
    client = StoryClient(prose="Мы приехали.", extra=f"{ONE_DAY_CLAIM} {GOOD_TAIL}")

    story = tell(client, span_text=years_span(), photos=5)

    assert client.staged("expand")
    assert "В конце этого дня" not in story.narration
    assert GOOD_TAIL in story.narration


# --- AC11: the time check ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language"),
    [
        pytest.param(ONE_DAY_CLAIM, "ru", id="v-konce-etogo-dnya"),
        pytest.param("В тот день мы смеялись до слёз.", "ru", id="v-tot-den"),
        pytest.param("At the end of this day I understood him.", "en", id="this-day"),
        pytest.param("That day we laughed until we cried.", "en", id="that-day"),
        pytest.param("It was one day I will never forget.", "en", id="one-day"),
        pytest.param("Today we laughed until we cried.", "en", id="today"),
    ],
)
def test_a_one_day_claim_in_a_longer_film_is_a_problem(text, language):
    assert story_problems(text, language, span=years_span())


def test_a_one_day_claim_in_a_longer_film_is_rewritten():
    client = StoryClient(prose=ONE_DAY_PROSE)

    tell(client, span_text=years_span())

    rewrites = client.staged("rewrite")
    assert rewrites
    assert ONE_DAY_CLAIM in rewrites[0]


def test_the_review_is_shown_the_time_span():
    client = StoryClient()

    tell(client, span_text=years_span())

    reviews = client.staged("review")
    assert reviews
    assert FIRST_DATE in reviews[0] and LAST_DATE in reviews[0]
