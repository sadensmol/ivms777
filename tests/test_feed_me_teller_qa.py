"""TECH-76: a film told by "me" names me and my relations on each photograph line; every
other film keeps the bare names; the film of a tribute about me is told by me with any
narrator (design §11.1)."""

import pytest

from albums.memory_store import Memory, replace_memories
from feed.build import build_presentation
from feed.mood import HIGH
from feed.saved_voices import add_example, create_voice
from feed.signals import ShotSignal, relation_phrase, with_relations
from ingest.people import Relation, relations_by_name, set_relation
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.test_feed_build import (
    FakeModels,
    PresetModels,
    SavedModels,
    clip,
    edit_passage,
    hear,
    match_prompts,
    narrate_with,
    narrate_with_preset,
    told,
)
from tests.test_tribute_qa import store_tribute

OWNER = 1
SERGEY = "Sergey"
ANNA = "Anna"
MAX = "Max"
PHOTOS = (1, 2, 3)
EDITED = "The light was silver."

PHRASES_EN = {
    Relation.ME: "me", Relation.WIFE: "my wife", Relation.HUSBAND: "my husband",
    Relation.SON: "my son", Relation.DAUGHTER: "my daughter", Relation.MOTHER: "my mother",
    Relation.FATHER: "my father", Relation.BROTHER: "my brother", Relation.SISTER: "my sister",
    Relation.GRANDMOTHER: "my grandmother", Relation.GRANDFATHER: "my grandfather",
    Relation.GRANDSON: "my grandson", Relation.GRANDDAUGHTER: "my granddaughter",
    Relation.AUNT: "my aunt", Relation.UNCLE: "my uncle", Relation.NIECE: "my niece",
    Relation.NEPHEW: "my nephew", Relation.FRIEND: "my friend",
}
PHRASES_RU = {
    Relation.ME: "я", Relation.WIFE: "моя жена", Relation.HUSBAND: "мой муж",
    Relation.SON: "мой сын", Relation.DAUGHTER: "моя дочь", Relation.MOTHER: "моя мама",
    Relation.FATHER: "мой папа", Relation.BROTHER: "мой брат", Relation.SISTER: "моя сестра",
    Relation.GRANDMOTHER: "моя бабушка", Relation.GRANDFATHER: "мой дедушка",
    Relation.GRANDSON: "мой внук", Relation.GRANDDAUGHTER: "моя внучка",
    Relation.AUNT: "моя тётя", Relation.UNCLE: "мой дядя", Relation.NIECE: "моя племянница",
    Relation.NEPHEW: "мой племянник", Relation.FRIEND: "мой друг",
}


def _signal(photo_id: int, people: tuple[str, ...]) -> ShotSignal:
    return ShotSignal(photo_id=photo_id, width=4000, height=3000, shot_at="2025-07-12T10:00:00",
                      caption=f"caption {photo_id}", description=f"a picnic {photo_id}",
                      place="Riga", tags={"vibe": "joyful"}, scores={"vibe": 0.9},
                      vector=None, people=people)


# --- unit: the phrases and the labelled signals -----------------------------------------


def test_every_relation_has_its_english_phrase():
    assert {relation: relation_phrase(relation, "en") for relation in Relation} == PHRASES_EN


def test_every_relation_has_its_russian_phrase():
    assert {relation: relation_phrase(relation, "ru") for relation in Relation} == PHRASES_RU


def test_another_language_reads_the_english_phrase():
    assert relation_phrase(Relation.WIFE, "de") == "my wife"
    assert relation_phrase(Relation.ME, "de") == "me"


def test_with_relations_labels_each_related_name_and_keeps_everything_else():
    signals = [_signal(1, (ANNA, MAX, SERGEY)), _signal(2, ())]

    labelled = with_relations(signals, {SERGEY: Relation.ME, ANNA: Relation.WIFE}, "en")

    assert [signal.people for signal in labelled] == [
        (f"{ANNA} (my wife)", MAX, f"{SERGEY} (me)"), ()]
    assert [(s.photo_id, s.caption, s.description, s.place, s.tags) for s in labelled] == [
        (s.photo_id, s.caption, s.description, s.place, s.tags) for s in signals]


# --- the film ----------------------------------------------------------------------------


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


@pytest.fixture
def voices(tmp_path):
    return LocalStorage(tmp_path / "voices")


def _photos(conn) -> None:
    for pid in PHOTOS:
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")


def _face(conn, photo_id: int, person_id: int) -> None:
    add_face(conn, photo_id=photo_id, group_id=add_face_group(conn, person_id=person_id),
             vector=(1.0, 0.0))


@pytest.fixture
def family(conn) -> dict[str, int]:
    """Sergey is me, Anna is my wife, Max has no relation. Sergey is on photo 1, Anna and
    Max on photo 2, nobody on photo 3."""
    _photos(conn)
    people = {name: add_person(conn, name=name) for name in (SERGEY, ANNA, MAX)}
    _face(conn, 1, people[SERGEY])
    _face(conn, 2, people[ANNA])
    _face(conn, 2, people[MAX])
    set_relation(conn, OWNER, people[SERGEY], Relation.ME)
    set_relation(conn, OWNER, people[ANNA], Relation.WIFE)
    return people


@pytest.fixture
def memory_group(conn, family):
    replace_memories(conn, OWNER, [Memory("Picnic", "A warm afternoon.", list(PHOTOS), "sig")])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


@pytest.fixture
def tribute_about_me(conn, family):
    return store_tribute(conn, title="Sergey and the cake", description="Cake everywhere.",
                         photo_ids=list(PHOTOS), person_id=family[SERGEY], person_name=SERGEY)


def _voice_of(conn, voices, person_id: int, *, language: str = "en") -> int:
    voice = create_voice(conn, OWNER, f"Voice {person_id}", person_id=person_id)
    hear(conn, add_example(conn, voices, OWNER, voice.id, language=language,
                           source="uploaded", data=clip(220.0)))
    return voice.id


def _photo_line(prompt: str, number: int) -> str:
    lines = [line for line in prompt.splitlines() if line.startswith(f"{number}. ")]
    assert len(lines) == 1, (number, prompt)
    return lines[0]


def _assert_told_by_me(result, models, *, me: str, wife: str) -> None:
    prompt = told(models)
    assert result.decisions["story"]["teller"] == SERGEY
    assert result.decisions["story"]["teller_is_me"] is True
    assert f"{SERGEY} ({me})" in _photo_line(prompt, 1)
    line = _photo_line(prompt, 2)
    assert f"{ANNA} ({wife})" in line
    assert MAX in line and f"{MAX} (" not in line


def _assert_bare_names(result, models) -> None:
    prompt = told(models)
    assert result.decisions["story"]["teller_is_me"] is False
    first, second = _photo_line(prompt, 1), _photo_line(prompt, 2)
    assert SERGEY in first and f"{SERGEY} (" not in first
    assert ANNA in second and f"{ANNA} (" not in second


def _assert_family_related(conn) -> None:
    assert relations_by_name(conn, OWNER) == {SERGEY: Relation.ME, ANNA: Relation.WIFE}


# --- AC6: a film told by me --------------------------------------------------------------


def test_a_film_narrated_by_my_saved_voice_is_told_by_me_with_my_relations(
        conn, family, memory_group, audio, voices):
    narrate_with(conn, memory_group, _voice_of(conn, voices, family[SERGEY]))
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group, voices=voices)

    assert result.status == "ready"
    _assert_told_by_me(result, models, me="me", wife="my wife")


def test_a_russian_film_narrated_by_my_saved_voice_writes_the_relations_in_russian(
        conn, family, memory_group, audio, voices):
    voice = _voice_of(conn, voices, family[SERGEY], language="ru")
    narrate_with(conn, memory_group, voice, language="ru")
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group, voices=voices,
                                language="ru")

    assert result.status == "ready"
    _assert_told_by_me(result, models, me="я", wife="моя жена")


# --- AC7: every other film keeps the bare names -------------------------------------------


def test_a_film_narrated_by_another_persons_saved_voice_keeps_the_bare_names(
        conn, family, memory_group, audio, voices):
    _assert_family_related(conn)
    narrate_with(conn, memory_group, _voice_of(conn, voices, family[ANNA]))
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group, voices=voices)

    assert result.decisions["story"]["teller"] == ANNA
    _assert_bare_names(result, models)


def test_a_preset_film_keeps_the_bare_names(conn, family, memory_group, audio):
    _assert_family_related(conn)
    narrate_with_preset(conn, memory_group, "af_bella")
    models = PresetModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group)

    assert result.decisions["story"]["teller"] is None
    _assert_bare_names(result, models)


def test_an_automatic_film_keeps_the_bare_names(conn, family, memory_group, audio):
    _assert_family_related(conn)
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group)

    assert result.decisions["story"]["teller"] is None
    _assert_bare_names(result, models)


def test_an_edited_narration_of_a_film_in_my_voice_keeps_the_bare_names(
        conn, family, memory_group, audio, voices):
    _assert_family_related(conn)
    narrate_with(conn, memory_group, _voice_of(conn, voices, family[SERGEY]))
    build_presentation(conn, SavedModels(), audio, OWNER, memory_group, voices=voices)
    edit_passage(conn, memory_group, 1, EDITED)
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, memory_group, voices=voices)

    assert result.decisions["story"]["source"] == "draft"
    assert result.decisions["story"]["teller"] is None
    assert result.decisions["story"]["teller_is_me"] is False
    prompts = match_prompts(models)
    assert prompts
    for prompt in prompts:
        first, second = _photo_line(prompt, 1), _photo_line(prompt, 2)
        assert SERGEY in first and f"{SERGEY} (" not in first
        assert ANNA in second and f"{ANNA} (" not in second


# --- AC9: the film of a tribute about me is told by me ------------------------------------


def test_an_automatic_film_of_a_tribute_about_me_is_told_by_me(conn, tribute_about_me, audio):
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH
    assert "tribute" in told(models).casefold()


def test_a_preset_film_of_a_tribute_about_me_is_told_by_me(conn, tribute_about_me, audio):
    narrate_with_preset(conn, tribute_about_me, "af_bella")
    models = PresetModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH


def test_a_film_of_a_tribute_about_me_in_my_wifes_voice_is_still_told_by_me(
        conn, family, tribute_about_me, audio, voices):
    narrate_with(conn, tribute_about_me, _voice_of(conn, voices, family[ANNA]))
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me, voices=voices)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH
