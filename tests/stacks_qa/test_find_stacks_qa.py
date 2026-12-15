"""AC1, AC2: the pure grouping of look-alike shots and the one-tile-per-stack collapse."""

from datetime import UTC, datetime, timedelta

from ingest.stacks import (
    StackParams,
    StackPhoto,
    StackRef,
    Tile,
    collapse_stacks,
    find_stacks,
    params_from,
)
from tests.stacks_qa.support import look_alike, unit_vector

PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)
START = datetime(2025, 7, 12, 10, 0, 0, tzinfo=UTC)
STACK_ID = 7


def _photo(photo_id: int, seconds: int, vector: list[float]) -> StackPhoto:
    return StackPhoto(photo_id=photo_id, shot_at=START + timedelta(seconds=seconds), vector=vector)


def _groups(photos: list[StackPhoto]) -> set[frozenset[int]]:
    return {frozenset(group) for group in find_stacks(photos, PARAMS)}


def test_default_settings_give_the_planned_bounds(settings):
    assert params_from(settings) == PARAMS


def test_look_alike_shots_seconds_apart_form_one_stack():
    photos = [_photo(1, 0, unit_vector(0)), _photo(2, 5, look_alike(0.97, 1)),
              _photo(3, 10, look_alike(0.97, 2))]

    assert _groups(photos) == {frozenset({1, 2, 3})}


def test_a_gap_of_exactly_the_bound_still_stacks():
    photos = [_photo(1, 0, unit_vector(0)), _photo(2, 60, unit_vector(0))]

    assert _groups(photos) == {frozenset({1, 2})}


def test_a_shot_one_second_past_the_gap_bound_stays_out():
    photos = [_photo(1, 0, unit_vector(0)), _photo(2, 5, unit_vector(0)),
              _photo(3, 66, unit_vector(0))]

    assert _groups(photos) == {frozenset({1, 2})}


def test_a_shot_under_the_cosine_bound_stays_out():
    photos = [_photo(1, 0, unit_vector(0)), _photo(2, 5, unit_vector(0)),
              _photo(3, 7, look_alike(0.91, 3))]

    assert _groups(photos) == {frozenset({1, 2})}


def test_collapse_puts_one_tile_per_stack_at_its_first_place_showing_the_cover():
    ref = StackRef(stack_id=STACK_ID, cover_id=2, size=3)
    membership = {1: ref, 2: ref, 3: ref}

    tiles = collapse_stacks([4, 3, 2, 1, 5], membership)

    assert tiles == [Tile(photo_id=4, stack=None), Tile(photo_id=2, stack=ref),
                     Tile(photo_id=5, stack=None)]


def test_collapse_shows_the_first_listed_member_when_the_cover_is_filtered_out():
    ref = StackRef(stack_id=STACK_ID, cover_id=2, size=3)
    membership = {1: ref, 2: ref, 3: ref}

    tiles = collapse_stacks([4, 3, 1], membership)

    assert tiles == [Tile(photo_id=4, stack=None), Tile(photo_id=3, stack=ref)]
