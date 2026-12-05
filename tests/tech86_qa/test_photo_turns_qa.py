"""TECH-86 AC5, AC6: photographs take turns. A photograph returns only after every one
was shown, each matching call lists only the waiting ones, and no photograph follows
itself (design §11.1)."""

import json
import re
from itertools import pairwise

import pytest

from feed.story import Story, match_photographs
from tests.tech86_qa.support import listed

BEACH, CAKE, DOG = "Photo of the beach", "Photo of the cake", "Photo of the dog"
PHOTOS = [BEACH, CAKE, DOG]
SENTENCE = re.compile(r"^Sentence: (.*)$", re.MULTILINE)


class Matcher:
    """The matching model. `answers` are given in turn (a raw reply or an Exception;
    the last repeats). Without them it answers the listed number of the photograph the
    sentence names (`about=<photo>`), else 1."""

    def __init__(self, answers: tuple = ()) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if self.answers:
            reply = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            if isinstance(reply, Exception):
                raise reply
            return reply
        found = SENTENCE.search(prompt)
        wanted = found.group(1).split("about=", 1)[-1] if found else ""
        photos = listed(prompt)
        number = photos.index(wanted) + 1 if wanted in photos else 1
        return json.dumps({"photo": number})


def story_of(sentences: list[str], start: int = 0) -> Story:
    return Story(
        narration=" ".join(sentences),
        cards=(),
        music_prompt="",
        script=tuple((start, text) for text in sentences),
    )


def shown(story: Story) -> list[int]:
    return [photo for photo, _text in story.script]


def about(*photos: str) -> list[str]:
    return [f"Passage {at} about={photo}" for at, photo in enumerate(photos, 1)]


# --- AC5 ---------------------------------------------------------------------------------


def test_every_photograph_is_shown_before_one_returns():
    told = about(BEACH, BEACH, BEACH, BEACH, BEACH, BEACH)

    story = match_photographs(Matcher(), "gemma", story_of(told), PHOTOS, 3, None)

    assert sorted(shown(story)[:3]) == [0, 1, 2]


def test_a_matching_call_lists_only_the_waiting_photographs_and_its_answer_maps_back():
    told = about(BEACH, DOG, CAKE)
    model = Matcher(answers=('{"photo": 1}', '{"photo": 2}'))

    story = match_photographs(model, "gemma", story_of(told), PHOTOS, 3, None)

    assert listed(model.prompts[0]) == [BEACH, CAKE, DOG]
    assert listed(model.prompts[1]) == [CAKE, DOG]
    assert shown(story) == [0, 2, 1]


def test_the_last_waiting_photograph_needs_no_call():
    told = about(BEACH, CAKE, DOG)
    model = Matcher()

    story = match_photographs(model, "gemma", story_of(told), PHOTOS, 3, None)

    assert len(model.prompts) == 2
    assert not [prompt for prompt in model.prompts if told[2] in prompt]
    assert shown(story) == [0, 1, 2]


def test_a_film_of_one_photograph_asks_nothing():
    model = Matcher()

    story = match_photographs(
        model, "gemma", story_of(about(BEACH, BEACH, BEACH)), [BEACH], 1, None
    )

    assert model.prompts == []
    assert shown(story) == [0, 0, 0]


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("this is not json", id="unparsable"),
        pytest.param('{"photo": 9}', id="out-of-range"),
        pytest.param('{"photo": 0}', id="zero"),
        pytest.param('{"photo": "x"}', id="not-a-number"),
        pytest.param(RuntimeError("the server went away"), id="raised"),
    ],
)
def test_an_unusable_or_failed_match_gives_the_first_waiting_photograph(reply):
    told = about(DOG, DOG, DOG)

    story = match_photographs(
        Matcher(answers=(reply,)), "gemma", story_of(told, start=2), PHOTOS, 3, None
    )

    assert shown(story) == [0, 1, 2]


def test_a_cancel_gives_each_passage_the_first_waiting_photograph():
    model = Matcher()

    story = match_photographs(
        model,
        "gemma",
        story_of(about(DOG, DOG, DOG), start=2),
        PHOTOS,
        3,
        None,
        cancelled=lambda: True,
    )

    assert model.prompts == []
    assert shown(story) == [0, 1, 2]


# --- AC6 ---------------------------------------------------------------------------------


def test_two_photographs_never_follow_themselves():
    told = about(BEACH, BEACH, BEACH, BEACH, BEACH)

    story = match_photographs(Matcher(), "gemma", story_of(told), [BEACH, CAKE], 2, None)

    photos = shown(story)
    assert all(left != right for left, right in pairwise(photos)), photos


def test_a_new_round_does_not_start_with_the_photograph_just_shown():
    told = about(BEACH, CAKE, DOG, DOG, DOG, DOG)

    story = match_photographs(Matcher(), "gemma", story_of(told), PHOTOS, 3, None)

    photos = shown(story)
    assert all(left != right for left, right in pairwise(photos)), photos
