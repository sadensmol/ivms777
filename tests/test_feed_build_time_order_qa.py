"""TECH-82 — a built film never goes back in time (design §11.1), for a memory, a tribute,
an edited narration and a film with no script."""

import json

import pytest

from albums.memory_store import Memory, add_tribute, replace_memories
from feed import build
from feed.build import build_presentation
from feed.story import Story
from storage.local import LocalStorage
from tests.factories import add_person, add_photo
from tests.test_feed_build import FakeModels, OutOfOrder, draft_row, edit_passage, told

OWNER = 1
SIGNATURE = "sig"
STORED = [3, 1, 2]
TAKEN_AT = {1: "2025-07-12T11:00:00", 2: "2025-07-12T12:00:00", 3: "2025-07-12T13:00:00"}
EDITED_TEXT = "A cold morning by the water."


class InOrder(FakeModels):
    """Stage 2 lays the three sentences over photographs 1, 2 and 3 of the listing."""

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        if "EACH PHOTOGRAPH" not in prompt:
            return super().text_complete(model, messages, json_schema=json_schema, **kw)
        self.story_prompts.append(prompt)
        return json.dumps({
            "script": [{"sentence": n, "shot": n, "voice": ""} for n in (1, 2, 3)],
            "narration": "", "narrator": "", "cards": [],
            "music_prompt": "warm ambient drone, no vocals",
        })


def _photos(conn) -> None:
    for photo_id, shot_at in TAKEN_AT.items():
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", width=4000, height=3000,
                  ai_title=f"caption {photo_id}", shot_at=shot_at)


@pytest.fixture
def memory_out_of_time(conn):
    _photos(conn)
    replace_memories(conn, OWNER, [Memory("Beach day", "Warm afternoon.", STORED, SIGNATURE)])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


@pytest.fixture
def memory_in_time(conn):
    _photos(conn)
    replace_memories(conn, OWNER, [Memory("Beach day", "Warm afternoon.", [1, 2, 3],
                                          SIGNATURE)])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


@pytest.fixture
def tribute_out_of_time(conn):
    _photos(conn)
    anna = add_person(conn, name="Anna")
    return add_tribute(conn, OWNER, Memory("Anna's day", "Cake.", STORED, SIGNATURE,
                                           kind="tribute", person_id=anna,
                                           person_name="Anna"))


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def _shown(result) -> list[int]:
    return [shot["photo_id"] for shot in result.timeline["shots"]]


# --- AC1, AC2: the film plays the photographs in the order they were taken --------------


def test_a_memory_stored_out_of_time_plays_oldest_first(conn, memory_out_of_time, audio):
    result = build_presentation(conn, InOrder(), audio, OWNER, memory_out_of_time)

    assert _shown(result) == [1, 2, 3]


def test_a_tribute_stored_out_of_time_plays_oldest_first(conn, tribute_out_of_time, audio):
    result = build_presentation(conn, InOrder(), audio, OWNER, tribute_out_of_time)

    assert result.decisions["story"]["tribute"] == "Anna"
    assert _shown(result) == [1, 2, 3]


# --- AC3: the built film's story prompt lists the photographs oldest first, dated -------


def test_the_story_writer_is_shown_the_photographs_oldest_first_with_their_times(
        conn, memory_out_of_time, audio):
    models = InOrder()

    build_presentation(conn, models, audio, OWNER, memory_out_of_time)

    lines = [line for line in told(models).splitlines() if line[:2] in ("1.", "2.", "3.")]
    assert lines == ["1. caption 1 · 2025-07-12 11:00",
                     "2. caption 2 · 2025-07-12 12:00",
                     "3. caption 3 · 2025-07-12 13:00"]


# --- AC4, AC6: matches that go back in time are held and recorded ----------------------


def test_a_film_whose_matches_go_back_in_time_never_goes_back(conn, memory_in_time, audio):
    result = build_presentation(conn, OutOfOrder([2, 0, 1, 2]), audio, OWNER, memory_in_time)

    assert _shown(result) == [1, 1, 2, 3]
    assert [p["text"] for p in result.timeline["passages"]] == [
        "A warm afternoon by the water with nowhere at all to be.",
        "The light came off the surface of it in long sheets.",
        "Somebody laughed and the gulls rose off the jetty at once.",
        "We stayed there until the whole day went cold.",
    ]
    story = result.decisions["story"]
    assert story["votes"] == [2, 0, 1, 2]
    assert story["photos"] == [0, 0, 1, 2]
    assert story["held"] == [0]
    assert story["memory_order"] == "broken"


# --- AC7: an edited narration gets the same guard and keeps its words -------------------


def test_an_edited_narration_never_goes_back_in_time_and_keeps_its_words(
        conn, memory_in_time, audio):
    build_presentation(conn, OutOfOrder([0, 1, 2, 2]), audio, OWNER, memory_in_time)
    edit_passage(conn, memory_in_time, 0, EDITED_TEXT)
    written = [p["text"] for p in json.loads(draft_row(conn, memory_in_time)["passages_json"])]

    models = OutOfOrder([2, 0, 1, 2])
    result = build_presentation(conn, models, audio, OWNER, memory_in_time)

    assert _shown(result) == [1, 1, 2, 3]
    assert [p["text"] for p in result.timeline["passages"]] == models.segments == written
    assert written[0] == EDITED_TEXT
    assert result.decisions["story"]["source"] == "draft"
    assert result.decisions["story"]["held"] == [0]


def test_an_edited_passage_with_no_vote_cannot_take_the_film_back(conn, memory_in_time, audio):
    build_presentation(conn, OutOfOrder([0, 1, 1, 2]), audio, OWNER, memory_in_time)
    edit_passage(conn, memory_in_time, 0, EDITED_TEXT)

    result = build_presentation(conn, OutOfOrder([2]), audio, OWNER, memory_in_time)

    assert result.decisions["story"]["votes"] == [2, None, None, None]
    # The guard plays photographs 2, 2, 2, 3; the first repeat moves on so every photograph
    # is shown, still in time order (TECH-86).
    assert [p["photo_id"] for p in result.timeline["passages"]] == [1, 2, 2, 3]
    assert result.decisions["story"]["held"] == [0]


# --- AC8: a film with no script keeps the order it was read in -------------------------


def test_a_film_with_no_script_is_never_reordered_by_the_conductor(
        conn, memory_out_of_time, audio, monkeypatch):
    def wordless(*_args, **_kwargs) -> Story:
        return Story(narration=FakeModels.PROSE_EN, cards=(), music_prompt="warm drone")

    monkeypatch.setattr(build, "write_story", wordless)
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, memory_out_of_time)

    assert models.arranged
    assert result.decisions["story"]["passages"] == 0
    assert _shown(result) == [1, 2, 3]
