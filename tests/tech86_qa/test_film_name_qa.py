"""TECH-86 AC1, AC2, AC3: a film calls a person by the nickname, else by the first word of
the stored name; a tribute is written with that name (design §11, §11.1)."""

import pytest

from albums.tribute import compose_tribute
from feed.build import build_presentation
from ingest.people import film_name, get_person, set_nickname
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.tech86_qa.support import (
    FIRST_NAME,
    FULL_NAME,
    NICKNAME,
    OWNER,
    SURNAME,
    add_memory,
    face_of,
    person_named,
    photo_line,
    told,
)
from tests.test_feed_build import FakeModels, SavedModels, clip, hear, narrate_with
from tests.test_tribute_qa import TributeModel, add_person_photos, answer, store_tribute

ONE_DAY = {1: "2025-07-12T11:00:00", 2: "2025-07-12T12:00:00", 3: "2025-07-12T13:00:00"}
LEGEND_TITLE = "The Legend of the Garden Hose"
LEGEND_TEXT = "Nobody stayed dry, and he laughed the loudest."
CONDUCTOR_MARK = "THE PHOTOGRAPHS available to you"
MATCH_MARK = "Which numbered photograph"


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


@pytest.fixture
def voices(tmp_path):
    return LocalStorage(tmp_path / "voices")


@pytest.fixture
def memory_group(conn):
    return add_memory(conn, ONE_DAY)


# --- AC1: the film name rule ------------------------------------------------------------


def test_a_person_without_a_nickname_is_called_by_the_first_word_of_the_name():
    assert film_name(FULL_NAME, None) == FIRST_NAME


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param("  Денис   Петров  ", FIRST_NAME, id="padded"),
        pytest.param(FIRST_NAME, FIRST_NAME, id="one-word"),
        pytest.param("Anna Maria Lopez", "Anna", id="three-words"),
    ],
)
def test_the_film_name_is_the_first_word_of_any_stored_name(name, expected):
    assert film_name(name, None) == expected


def test_a_nickname_is_the_film_name():
    assert film_name(FULL_NAME, NICKNAME) == NICKNAME


def test_every_film_prompt_calls_the_person_by_the_first_name(conn, memory_group, audio):
    face_of(conn, 2, person_named(conn))
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, memory_group)

    assert not [prompt for prompt in models.story_prompts if SURNAME in prompt]
    assert FIRST_NAME in photo_line(told(models), 2)
    conductor = [p for p in models.story_prompts if CONDUCTOR_MARK in p]
    assert conductor and all(FIRST_NAME in p for p in conductor)
    assert any(FIRST_NAME in p for p in models.story_prompts if MATCH_MARK in p)


def test_the_teller_is_called_by_the_first_name(conn, memory_group, audio, voices):
    from feed.saved_voices import add_example, create_voice

    voice = create_voice(conn, OWNER, "Grandpa's voice", person_id=person_named(conn))
    hear(
        conn,
        add_example(
            conn, voices, OWNER, voice.id, language="en", source="uploaded", data=clip(220.0)
        ),
    )
    narrate_with(conn, memory_group, voice.id)
    models = SavedModels()

    build_presentation(conn, models, audio, OWNER, memory_group, voices=voices)

    prompt = told(models)
    assert SURNAME not in prompt
    assert FIRST_NAME in prompt


def test_a_tribute_film_is_told_to_the_first_name(conn, audio):
    for pid, shot_at in ONE_DAY.items():
        add_photo(
            conn,
            photo_id=pid,
            content_hash=f"h{pid}",
            thumb_key=f"{pid}.jpg",
            width=4000,
            height=3000,
            ai_title=f"caption {pid}",
            shot_at=shot_at,
        )
    person = person_named(conn)
    group = store_tribute(
        conn,
        title="A big day out",
        description="Cake and candles.",
        photo_ids=list(ONE_DAY),
        person_id=person,
        person_name=FULL_NAME,
    )
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, group)

    prompt = told(models)
    assert SURNAME not in prompt
    assert FIRST_NAME in prompt


# --- AC2: a nickname replaces the first name in the film --------------------------------


def test_a_saved_nickname_is_the_name_in_every_film_prompt(conn, memory_group, audio):
    person = person_named(conn)
    face_of(conn, 2, person)
    set_nickname(conn, OWNER, person, NICKNAME)
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, memory_group)

    assert NICKNAME in photo_line(told(models), 2)
    assert not [
        prompt for prompt in models.story_prompts if FIRST_NAME in prompt or SURNAME in prompt
    ]


def test_set_nickname_stores_the_nickname(conn):
    person = person_named(conn)

    set_nickname(conn, OWNER, person, NICKNAME)

    stored = get_person(conn, OWNER, person)
    assert stored is not None
    assert stored.nickname == NICKNAME
    assert stored.name == FULL_NAME


# --- AC3: a tribute is written with the film name ---------------------------------------


def test_a_tribute_is_written_to_the_first_name(conn):
    person = add_person_photos(conn, FULL_NAME, {1: 0, 2: 1, 3: 2})
    model = TributeModel({FIRST_NAME: answer(LEGEND_TITLE, LEGEND_TEXT, [1, 2, 3])})

    compose_tribute(
        conn, model, "planner", OWNER, get_person(conn, OWNER, person), [1, 2, 3], signature="sig"
    )

    prompt = model.writing_prompts[0]
    assert SURNAME not in prompt
    assert FIRST_NAME in prompt


def test_a_tribute_title_without_the_name_gets_the_first_name(conn):
    person = add_person_photos(conn, FULL_NAME, {1: 0, 2: 1, 3: 2})
    model = TributeModel({FIRST_NAME: answer(LEGEND_TITLE, LEGEND_TEXT, [1, 2, 3])})

    tribute = compose_tribute(
        conn, model, "planner", OWNER, get_person(conn, OWNER, person), [1, 2, 3], signature="sig"
    )

    assert tribute is not None
    assert SURNAME not in tribute.title
    assert tribute.title.startswith(FIRST_NAME)
    assert LEGEND_TITLE in tribute.title
