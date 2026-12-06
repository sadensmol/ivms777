"""TECH-86 AC5, AC6 (owner's rule after the TECH-82 merge, "Both"): the film never goes
back in time, and where the time order allows, a passage moves on to the next photograph
not shown yet instead of repeating the one before it (design §11.1).

The photographs are numbered in the order they were taken, so a film in time order is one
whose passages' photographs never decrease."""

import json
import random
from itertools import pairwise

import pytest

from feed.story import Story, in_time_order, match_photographs

RANDOM_SEED = 86
RANDOM_FILMS = 300


class Voting:
    """The matching model: answers each call with the next 0-based vote as its 1-based
    number, or the next raw reply, or raises the next exception; "{}" when none is left."""

    def __init__(self, answers=()) -> None:
        self.answers = list(answers)
        self.calls = 0

    def text_complete(self, *_args, **_kwargs):
        self.calls += 1
        answer = self.answers.pop(0) if self.answers else "{}"
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"photo": answer + 1}) if isinstance(answer, int) else answer


def texts(count: int) -> list[str]:
    return [f"Photo {number}" for number in range(1, count + 1)]


def came_with(photos: list[int]) -> Story:
    told = [f"Passage {at}." for at in range(1, len(photos) + 1)]
    return Story(
        narration=" ".join(told), cards=(), music_prompt="", script=tuple(zip(photos, told))
    )


def shown(story: Story) -> list[int]:
    return [photo for photo, _text in story.script]


def matched(votes: list, photo_count: int, stage_2: list[int] | None = None, **kw) -> Story:
    story = came_with(stage_2 if stage_2 is not None else [0] * len(votes))
    return match_photographs(
        Voting(votes), "gemma", story, texts(photo_count), photo_count, None, **kw
    )


# --- AC5 ---------------------------------------------------------------------------------


def test_passages_that_all_match_one_photograph_move_on_through_the_rest():
    assert shown(matched([0, 0, 0, 0], 4)) == [0, 1, 2, 3]


def test_a_held_return_shows_the_next_unshown_photograph():
    story = matched([0, 1, 0, 3], 4)

    assert shown(story) == [0, 1, 2, 3]
    assert [text for _, text in story.script] == [f"Passage {at}." for at in range(1, 5)]


def test_a_repeat_moves_on_only_up_to_the_next_photograph_the_film_reaches():
    assert shown(matched([0, 0, 0, 2], 4)) == [0, 1, 1, 2]


def test_the_last_passages_move_on_to_the_photographs_after_them():
    assert shown(matched([1, 1, 1], 3)) == [1, 2, 2]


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
def test_an_unusable_or_failed_match_still_moves_on_instead_of_repeating(reply):
    assert shown(matched([reply, reply, reply], 3, stage_2=[0, 0, 0])) == [0, 1, 2]


def test_a_cancelled_match_still_moves_on_instead_of_repeating():
    model = Voting()

    story = match_photographs(
        model, "gemma", came_with([0, 0, 0]), texts(3), 3, None, cancelled=lambda: True
    )

    assert model.calls == 0
    assert shown(story) == [0, 1, 2]


# --- AC6 ---------------------------------------------------------------------------------


def _repeats_only_where_nothing_fits(photos: list[int], photo_count: int) -> bool:
    """A passage shows the photograph before it only when no photograph lies after it in
    time and before the next photograph the film moves on to (or the end of the film)."""
    for at in range(1, len(photos)):
        if photos[at] != photos[at - 1]:
            continue
        ahead = next((later for later in photos[at + 1 :] if later > photos[at]), photo_count)
        if photos[at] + 1 < ahead:
            return False
    return True


def test_a_film_never_goes_back_and_repeats_only_where_no_unshown_photograph_fits():
    generator = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_FILMS):
        photo_count = generator.randrange(2, 7)
        votes = [generator.randrange(photo_count) for _ in range(generator.randrange(2, 9))]

        photos = shown(matched(votes, photo_count))

        guarded = in_time_order(votes)
        case = (votes, photo_count, photos)
        assert all(a <= b for a, b in pairwise(photos)), case
        assert all(0 <= photo < photo_count for photo in photos), case
        assert all(
            photos[at] == guarded[at]
            for at in range(1, len(votes))
            if guarded[at] > guarded[at - 1]
        ), case
        assert _repeats_only_where_nothing_fits(photos, photo_count), case


def test_a_run_of_repeats_moves_on_up_to_the_next_kept_match():
    assert shown(matched([0, 3, 0, 0, 4], 6)) == [0, 1, 2, 3, 4]
