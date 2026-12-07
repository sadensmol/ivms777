"""TECH-82 — every film tells its photographs in the order they were taken (design §11.1).

Reading a memory oldest first, the capture time on each line of the story prompt, and the
guard that keeps a film from going back in time after each sentence is matched.
"""

import itertools
import json
import random

import pytest

from albums.memory_store import Memory, add_tribute, replace_memories
from feed.director import direct
from feed.signals import ShotSignal, read_signals
from feed.story import RESERVED_TOKENS, Story, in_time_order, match_photographs, write_story
from tests.factories import add_person, add_photo
from tests.test_feed_story import ENGLISH_PROSE, GOOD, PROSE, FakeClient, sig

OWNER = 1
SIGNATURE = "sig"
ELEVEN = "2025-07-12T11:00:00"
NOON = "2025-07-12T12:00:00"
ONE_PM = "2025-07-12T13:00:00"
TAKEN_AT = {1: ELEVEN, 2: NOON, 3: ONE_PM}

ELEVEN_LINE = "2025-07-12 11:00"
ONE_PM_LINE = "2025-07-12 13:00"
TIMES = [ELEVEN_LINE, "", ONE_PM_LINE]
PHOTO_LINES = ["A boat at the jetty", "Gulls over the water", "A cold sunset"]
EDIT3 = direct([sig(1), sig(2), sig(3)])
TELL_RULE_EN = "TELL IT IN THIS ORDER"
TELL_RULE_RU = "РАССКАЗЫВАЙ В ЭТОМ ПОРЯДКЕ"


def _photo(conn, photo_id: int, shot_at: str | None) -> None:
    add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
              width=4000, height=3000, ai_title=f"caption {photo_id}", shot_at=shot_at)


def _memory(conn, stored: list[int]) -> int:
    replace_memories(conn, OWNER, [Memory("Beach day", "Warm.", stored, SIGNATURE)])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


def _tribute(conn, stored: list[int]) -> int:
    anna = add_person(conn, name="Anna")
    return add_tribute(conn, OWNER, Memory("Anna's day", "Cake.", stored, SIGNATURE,
                                           kind="tribute", person_id=anna, person_name="Anna"))


def _read_ids(conn, group_id: int) -> list[int]:
    return [signal.photo_id for signal in read_signals(conn, group_id)]


def _numbered(prompt: str, number: int) -> str:
    lines = [line for line in prompt.splitlines() if line.startswith(f"{number}. ")]
    assert len(lines) == 1, (number, prompt)
    return lines[0]


# --- AC1: a memory's film reads its photographs oldest first ---------------------------


def test_a_memory_film_reads_its_photos_oldest_first(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    group_id = _memory(conn, [3, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3]


def test_undated_photos_come_after_the_dated_ones_in_stored_order(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    _photo(conn, 4, None)
    _photo(conn, 5, None)
    group_id = _memory(conn, [5, 3, 4, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3, 5, 4]


def test_photos_taken_at_the_same_time_keep_the_stored_order(conn):
    _photo(conn, 1, NOON)
    _photo(conn, 2, NOON)
    _photo(conn, 3, ELEVEN)
    group_id = _memory(conn, [2, 3, 1])

    assert _read_ids(conn, group_id) == [3, 2, 1]


# --- AC2: a tribute's film follows the same order --------------------------------------


def test_a_tribute_film_reads_its_photos_oldest_first(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    group_id = _tribute(conn, [3, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3]


def test_an_undated_tribute_photo_comes_last(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    _photo(conn, 4, None)
    group_id = _tribute(conn, [4, 2, 3, 1])

    assert _read_ids(conn, group_id) == [1, 2, 3, 4]


# --- AC3: the story prompt carries each photograph's time and the order rule ------------


def test_a_shot_says_when_it_was_taken_to_the_minute():
    shot = ShotSignal(photo_id=1, width=4000, height=3000, shot_at="2025-07-12T13:05:42",
                      caption="c", description="d", place=None, tags={}, scores={},
                      vector=None)

    assert shot.taken() == "2025-07-12 13:05"


def test_the_english_story_prompt_dates_each_line_and_asks_for_that_order():
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="en",
                photos=PHOTO_LINES, times=TIMES)

    told = client.prompt_of("tell")
    assert _numbered(told, 1) == f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}"
    assert _numbered(told, 2) == f"2. {PHOTO_LINES[1]}"
    assert _numbered(told, 3) == f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}"
    assert TELL_RULE_EN in told


def test_the_russian_story_prompt_dates_each_line_and_asks_for_that_order():
    client = FakeClient(GOOD, prose=PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="ru",
                photos=PHOTO_LINES, times=TIMES)

    told = client.prompt_of("tell")
    assert _numbered(told, 1) == f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}"
    assert _numbered(told, 2) == f"2. {PHOTO_LINES[1]}"
    assert _numbered(told, 3) == f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}"
    assert TELL_RULE_RU in told


def test_a_line_cut_to_fit_the_context_keeps_its_time():
    long_lines = [f"{text} " + "and the water was very still that day " * 80
                  for text in PHOTO_LINES]
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="en",
                photos=long_lines, times=TIMES, context_tokens=RESERVED_TOKENS + 1500)

    told = client.prompt_of("tell")
    first, second, third = (_numbered(told, n) for n in (1, 2, 3))
    assert len(first) < len(long_lines[0])
    assert first.endswith(f"… · {ELEVEN_LINE}")
    assert second.endswith("…")
    assert third.endswith(f"… · {ONE_PM_LINE}")


def test_the_extension_call_sees_the_same_dated_lines():
    client = FakeClient(GOOD, prose="We arrived.",
                        extra="Then we went out. The evening ended quietly.")

    write_story(client, "gemma", title="T", description="D",
                edit=direct([sig(i) for i in range(1, 6)]), language="en",
                photos=PHOTO_LINES, times=TIMES)

    extend = client.prompt_of("expand")
    assert f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}" in extend
    assert f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}" in extend


# --- AC5: the guard keeps the most matches and shows the most photographs --------------


@pytest.mark.parametrize(("proposed", "shown"), [
    pytest.param([5, 0, 1, 2, 3, 4], [0, 0, 1, 2, 3, 4], id="late-opening"),
    pytest.param([0, 1, 0, 2], [0, 1, 1, 2], id="return"),
    pytest.param([1, 0, 1], [0, 0, 1], id="more-photographs-win"),
    pytest.param([0, 1, 2], [0, 1, 2], id="already-in-order"),
])
def test_the_guard_shows_the_plans_examples(proposed, shown):
    assert in_time_order(proposed) == shown


@pytest.mark.parametrize(("proposed", "shown"), [
    pytest.param([1, 0], [1, 1], id="tie-keeps-the-earlier-passage"),
    pytest.param([2, 2, 0, 1], [0, 0, 0, 1], id="two-photographs-beat-one-repeated"),
    pytest.param([3, 1, 2, 0], [1, 1, 2, 2], id="a-late-tail-is-held"),
    pytest.param([4, 3, 2, 1, 0], [4, 4, 4, 4, 4], id="all-backwards"),
    pytest.param([2], [2], id="one-passage"),
])
def test_the_guard_on_edge_lists(proposed, shown):
    assert in_time_order(proposed) == shown


def _best_forward_set(photos: list[int]) -> tuple[int, int]:
    """Brute force: the size of the largest never-decreasing subsequence, and the most
    different photographs any subsequence of that size shows."""
    for size in range(len(photos), 0, -1):
        distinct = [len(set(chosen)) for chosen in itertools.combinations(photos, size)
                    if all(a <= b for a, b in itertools.pairwise(chosen))]
        if distinct:
            return size, max(distinct)
    return 0, 0


RANDOM_SEED = 82
RANDOM_LISTS = 400


def test_the_guard_never_goes_back_and_keeps_the_most_matches_on_any_list():
    generator = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_LISTS):
        photos = [generator.randrange(6) for _ in range(generator.randrange(1, 9))]

        shown = in_time_order(photos)

        size, distinct = _best_forward_set(photos)
        assert len(shown) == len(photos), photos
        assert all(a <= b for a, b in itertools.pairwise(shown)), (photos, shown)
        assert sum(a == b for a, b in zip(photos, shown)) == size, (photos, shown)
        assert len(set(shown)) == distinct, (photos, shown)
        assert set(shown) <= set(photos), (photos, shown)


# --- AC4, AC6: the matcher runs the guard and records what it changed ------------------

TEXTS = ("The boat.", "The gulls.", "The sunset.", "The walk home.")
LISTING = ["one", "two", "three", "four"]


class Voting:
    """Answers each matching call with the next 1-based photograph, or raises."""

    def __init__(self, answers):
        self.answers = list(answers)

    def text_complete(self, *_args, **_kwargs):
        answer = self.answers.pop(0) if self.answers else "{}"
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"photo": answer + 1}) if isinstance(answer, int) else answer


def _came_with(photos) -> Story:
    return Story(narration=" ".join(TEXTS), cards=((1, "The turn"),), music_prompt="strings",
                 narrator="xenia", script=tuple(zip(photos, TEXTS)),
                 voices=("", "aidar", "", ""), score=((0, "piano"),))


def test_votes_that_go_back_in_time_are_held_and_recorded():
    story = _came_with([0, 1, 2, 3])

    matched = match_photographs(Voting([3, 0, 1, 2]), "m", story, LISTING, 4, None)

    # The guard plays [0, 0, 1, 2]; four passages over four photographs then show each one
    # once, in time order, instead of repeating photograph 0 (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert [text for _, text in matched.script] == list(TEXTS)
    assert matched.votes == (3, 0, 1, 2)
    assert matched.held == (0, 1, 2, 3)
    assert matched.memory_order == "broken"
    assert (matched.cards, matched.voices, matched.score, matched.narrator,
            matched.narration) == (story.cards, story.voices, story.score, story.narrator,
                                   story.narration)


def test_stage_2s_own_photographs_are_guarded_when_no_vote_comes():
    story = _came_with([2, 0, 1, 3])

    matched = match_photographs(Voting(["{}", "{}", "{}", "{}"]), "m", story, LISTING, 4,
                                None)

    # The guard plays [0, 0, 1, 3]; the repeat moves on, so each photograph shows once
    # (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert matched.votes == (None, None, None, None)
    assert matched.held == (0, 1, 2)
    assert matched.memory_order == "broken"


def test_a_matcher_that_fails_part_way_still_never_goes_back():
    story = _came_with([0, 1, 2, 0])

    matched = match_photographs(Voting([2, RuntimeError("gone")]), "m", story, LISTING, 4,
                                None)

    # The guard plays [1, 1, 2, 2]; four passages over four photographs then show each one
    # once, in time order (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert matched.votes == (2, None, None, None)
    assert matched.held == (0, 3)
    assert [text for _, text in matched.script] == list(TEXTS)
