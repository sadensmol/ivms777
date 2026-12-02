"""TECH-67 AC10: a tribute's film is bright and lively, and its story is told as a funny
tribute to the named person, in English and in Russian — design §11.1."""

import pytest

from feed.build import build_presentation
from feed.mood import HIGH, SAMPLING
from feed.voice import offered
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.test_feed_build import FakeModels, told
from tests.test_tribute_qa import store_tribute

OWNER = 1
PERSON = "Anna"
PERSON_ID = 7
TITLE = "A big day out"
DESCRIPTION = "Cake, candles and a garden full of people."
RUSSIAN_TRIBUTE_WORDS = ("посвящ", "смешн", "весёл", "весел", "шутл", "забавн", "юмор",
                         "поздрав")


@pytest.fixture
def tribute(conn):
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    return store_tribute(conn, title=TITLE, description=DESCRIPTION, photo_ids=[1, 2, 3],
                         person_id=PERSON_ID, person_name=PERSON)


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def _tag_every_photo(conn, dimension: str, label: str) -> None:
    tag_id = conn.execute("INSERT INTO tags(dimension, label) VALUES (?, ?)",
                          (dimension, label)).lastrowid
    conn.executemany("INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'test')",
                     [(pid, tag_id) for pid in (1, 2, 3)])


def test_a_tribute_film_is_high_energy_and_told_as_a_tribute(conn, tribute, audio):
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, tribute)

    assert result.decisions["score"]["energy"] == HIGH
    assert models.scores[0]["guidance"] == SAMPLING[HIGH]["guidance"]
    assert models.scores[0]["temperature"] == SAMPLING[HIGH]["temperature"]
    prompt = told(models)
    assert PERSON in prompt
    assert "tribute" in prompt.casefold()


def test_a_tribute_film_of_sombre_photos_is_still_high_energy(conn, tribute, audio):
    _tag_every_photo(conn, "vibe", "melancholy")
    _tag_every_photo(conn, "emotion", "sad")

    result = build_presentation(conn, FakeModels(), audio, OWNER, tribute)

    assert result.decisions["score"]["energy"] == HIGH


def test_a_russian_tribute_film_is_told_as_a_tribute_in_russian(conn, tribute, audio):
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, tribute, language="ru")

    prompt = told(models)
    assert PERSON in prompt
    assert any(word in prompt.casefold() for word in RUSSIAN_TRIBUTE_WORDS)


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_calm_tribute_film_is_read_by_a_bright_narrator(conn, tribute, audio, language):
    # No narrator is cast, so the mood picks one (§11.1); calm photos must not pick it.
    _tag_every_photo(conn, "vibe", "calm")
    bright = {speaker.name for speaker in offered(language) if speaker.register == "bright"}

    result = build_presentation(conn, FakeModels(), audio, OWNER, tribute, language=language)

    assert result.decisions["cast"]["narrator_chosen_by"] == "mood"
    assert result.decisions["cast"]["narrator_used"] in bright
