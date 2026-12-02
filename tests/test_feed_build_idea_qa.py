"""TECH-68 — the build reads the memory's idea once, gives it to the story pass, the score
and the conductor, and records it (design §11.1). The idea is put in `memory_ideas`
directly, so these tests do not lean on the module that writes it."""

import json

import pytest

from albums.memory_store import Memory, replace_memories
from feed.build import build_presentation
from feed.notes import add_note
from feed.store import read_presentation
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.test_feed_build import (
    CONDUCTOR_MARKER,
    FakeModels,
    draft_row,
    dressed,
    edit_passage,
    no_story_pass,
    told,
)

IDEA = "grandma's 80th birthday, make it funny, jazz piano"
NOTE = "this is my brother Kostya"
EDITED = "The light was silver."
MUSIC_ASKED = "Upbeat jazz piano trio, playful and bright."


class AskingModels(FakeModels):
    """The dressing answer also says what the idea asks of the music."""

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        raw = super().text_complete(model, messages, json_schema=json_schema, **kw)
        answer = json.loads(raw)
        if isinstance(answer, dict) and "script" in answer:
            answer["music_asked"] = MUSIC_ASKED
        return json.dumps(answer)


@pytest.fixture
def memory_group(conn):
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, 1, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def store_idea(conn, group_id: int, text: str = IDEA) -> None:
    conn.execute("INSERT INTO memory_ideas(group_id, text, updated_at) VALUES (?, ?, ?)",
                 (group_id, text, "2026-12-02T10:00:00Z"))


def conductor(models) -> str:
    found = [p for p in models.story_prompts if CONDUCTOR_MARKER in p]
    assert found, "the conductor was never asked"
    return found[-1]


# --- AC4: the story pass is given the stored idea --------------------------------------


def test_a_stored_idea_reaches_the_telling_and_the_dressing_prompts(conn, memory_group, audio):
    store_idea(conn, memory_group)
    models = FakeModels()
    build_presentation(conn, models, audio, 1, memory_group)
    assert IDEA in told(models)
    assert IDEA in dressed(models)


# --- AC5: the asked music leads the score and is recorded ------------------------------


def test_the_asked_music_leads_every_section_and_is_recorded(conn, memory_group, audio):
    store_idea(conn, memory_group)
    models = AskingModels()
    result = build_presentation(conn, models, audio, 1, memory_group)
    assert result.status == "ready"
    score = result.decisions["score"]
    assert score.get("asked") == MUSIC_ASKED
    assert score["sections"]
    assert all(s["brief"].startswith(MUSIC_ASKED) for s in score["sections"])
    assert all(s["brief"].startswith(MUSIC_ASKED) for s in models.scores[-1]["sections"])


# --- AC6: the conductor reads the idea with the notes ----------------------------------


def test_a_stored_idea_reaches_the_conductor_without_any_note(conn, memory_group, audio):
    store_idea(conn, memory_group)
    models = FakeModels()
    build_presentation(conn, models, audio, 1, memory_group)
    assert IDEA in conductor(models)


def test_the_conductor_reads_the_idea_together_with_the_notes(conn, memory_group, audio):
    store_idea(conn, memory_group)
    add_note(conn, memory_group, 1.0, NOTE)
    models = FakeModels()
    build_presentation(conn, models, audio, 1, memory_group)
    prompt = conductor(models)
    assert IDEA in prompt
    assert NOTE in prompt


# --- AC7: every film records the idea it read ------------------------------------------


def test_the_film_records_the_idea_it_read(conn, memory_group, audio):
    store_idea(conn, memory_group)
    result = build_presentation(conn, FakeModels(), audio, 1, memory_group)
    assert result.decisions["story"].get("idea") == IDEA
    stored = read_presentation(conn, memory_group, "en").decisions
    assert stored["story"].get("idea") == IDEA


def test_a_film_with_no_idea_records_null(conn, memory_group, audio):
    result = build_presentation(conn, FakeModels(), audio, 1, memory_group)
    story = result.decisions["story"]
    assert "idea" in story
    assert story["idea"] is None


# --- AC8: a narration draft keeps its words ---------------------------------------------


def test_a_draft_keeps_its_words_and_the_idea_still_reaches_the_conductor(conn, memory_group,
                                                                         audio):
    build_presentation(conn, FakeModels(), audio, 1, memory_group)
    edit_passage(conn, memory_group, 1, EDITED)
    texts = [p["text"] for p in json.loads(draft_row(conn, memory_group)["passages_json"])]
    store_idea(conn, memory_group)
    models = FakeModels()
    result = build_presentation(conn, models, audio, 1, memory_group)
    assert result.status == "ready"
    assert no_story_pass(models)
    assert models.segments == texts
    assert EDITED in texts
    assert IDEA in conductor(models)
    assert result.decisions["story"]["source"] == "draft"
    assert result.decisions["story"].get("idea") == IDEA
