"""TECH-39 — the build tells the story writer who is in each photograph, and passes the
chosen saved voice's person as the teller (design §11.1 stage 3)."""

import pytest

from albums.memory_store import Memory, replace_memories
from feed.build import build_presentation
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.test_feed_build import (
    FakeModels,
    PresetModels,
    SavedModels,
    clip,
    hear,
    narrate_with,
    narrate_with_preset,
    saved_voice,
    told,
)

FIRST_PERSON = "in the first person"
THIRD_PERSON = "third person"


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


@pytest.fixture
def voices(tmp_path):
    return LocalStorage(tmp_path / "voices")


def photo_line(prompt: str, number: int) -> str:
    lines = [line for line in prompt.splitlines() if line.startswith(f"{number}. ")]
    assert len(lines) == 1, (number, prompt)
    return lines[0]


def name_face(conn, photo_id: int, name: str) -> None:
    group = add_face_group(conn, person_id=add_person(conn, name=name))
    add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))


# --- AC3: the people on the photograph lines -------------------------------------------


def test_a_photograph_line_names_the_person_recognised_in_it(conn, memory_group, audio):
    name_face(conn, 2, "Anna")
    models = FakeModels()
    build_presentation(conn, models, audio, 1, memory_group)
    line = photo_line(told(models), 2)
    assert line.startswith("2. caption 2")
    assert "Anna" in line[len("2. caption 2"):]


def test_a_photograph_line_names_every_person_and_leaves_unnamed_photos_bare(
        conn, memory_group, audio):
    name_face(conn, 2, "Anna")
    name_face(conn, 2, "Max")
    add_face(conn, photo_id=3, group_id=add_face_group(conn), vector=(0.0, 1.0))
    models = FakeModels()
    build_presentation(conn, models, audio, 1, memory_group)
    prompt = told(models)
    named = photo_line(prompt, 2)[len("2. caption 2"):]
    assert "Anna" in named and "Max" in named
    assert photo_line(prompt, 1) == "1. caption 1 · 2025-07-12 11:00"
    assert photo_line(prompt, 3) == "3. caption 3 · 2025-07-12 13:00"


# --- AC4: the chosen saved voice's person tells the story ------------------------------


def test_a_chosen_saved_voice_makes_its_person_the_teller(conn, memory_group, audio, voices):
    mum, _ = saved_voice(conn, voices, "Mum")
    narrate_with(conn, memory_group, mum)
    models = SavedModels()
    result = build_presentation(conn, models, audio, 1, memory_group, voices=voices)
    assert result.status == "ready"
    assert result.decisions["story"]["teller"] == "Mum"
    prompt = told(models)
    assert "Mum" in prompt and THIRD_PERSON in prompt and FIRST_PERSON in prompt


def test_the_teller_is_the_voices_person_not_the_voices_name(conn, memory_group, audio,
                                                              voices):
    from feed.saved_voices import add_example, create_voice

    anna = add_person(conn, name="Anna")
    voice = create_voice(conn, 1, "Grandma's voice", person_id=anna)
    hear(conn, add_example(conn, voices, 1, voice.id, language="en", source="uploaded",
                           data=clip(220.0)))
    narrate_with(conn, memory_group, voice.id)
    models = SavedModels()
    result = build_presentation(conn, models, audio, 1, memory_group, voices=voices)
    assert result.decisions["story"]["teller"] == "Anna"
    prompt = told(models)
    assert "Anna" in prompt and THIRD_PERSON in prompt
    assert "Grandma" not in prompt


def test_a_chosen_preset_film_has_an_unnamed_first_person_teller(conn, memory_group, audio):
    narrate_with_preset(conn, memory_group, "af_bella")
    models = PresetModels()
    result = build_presentation(conn, models, audio, 1, memory_group)
    assert result.decisions["story"]["teller"] is None
    prompt = told(models)
    assert FIRST_PERSON in prompt and THIRD_PERSON not in prompt


def test_an_automatic_film_has_an_unnamed_first_person_teller(conn, memory_group, audio,
                                                               voices):
    saved_voice(conn, voices, "Mum")
    models = FakeModels()
    result = build_presentation(conn, models, audio, 1, memory_group, voices=voices)
    assert result.decisions["story"]["teller"] is None
    prompt = told(models)
    assert FIRST_PERSON in prompt and THIRD_PERSON not in prompt
    assert "Mum" not in prompt
