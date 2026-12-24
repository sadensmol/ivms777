"""`memory_presentations` — one prepared feed per memory (design §6, §11.1)."""

import pytest

from albums.memory_store import (
    Memory,
    MemoryText,
    group_id_for_album_key,
    replace_memories,
    rewrite_memory,
)
from feed.ideas import (
    MAX_IDEA_CHARS,
    IdeaSuggestion,
    IdeaTooLong,
    idea_suggestions,
    read_idea,
    set_idea,
)
from feed.store import (
    FilmNarrator,
    Presentation,
    film_narrator,
    film_states,
    prune_orphan_audio,
    read_presentation,
    save_presentation,
)
from storage.local import LocalStorage
from tests.factories import add_photo


@pytest.fixture
def memory_group(conn):
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, 1, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


def _presentation(group_id: int, **over) -> Presentation:
    fields = {
        "group_id": group_id,
        "language": "en",
        "signature": "sig",
        "timeline": {"title": "Beach day", "shots": [{"photo_id": 1}]},
        "music_key": "aa/bb/aabb.wav",
        "narration_key": "cc/dd/ccdd.wav",
        "status": "ready",
        "error": None,
    }
    fields.update(over)
    return Presentation(**fields)


def test_save_then_read_round_trips(conn, memory_group):
    save_presentation(conn, _presentation(memory_group))
    stored = read_presentation(conn, memory_group, "en")
    assert stored.timeline["title"] == "Beach day"
    assert stored.music_key == "aa/bb/aabb.wav"
    assert stored.status == "ready"


def test_read_returns_none_when_never_prepared(conn, memory_group):
    assert read_presentation(conn, memory_group, "en") is None


def test_saving_twice_replaces_rather_than_duplicates(conn, memory_group):
    save_presentation(conn, _presentation(memory_group))
    save_presentation(conn, _presentation(memory_group, signature="sig2"))
    assert read_presentation(conn, memory_group, "en").signature == "sig2"
    n = conn.execute("SELECT count(*) AS n FROM memory_presentations").fetchone()["n"]
    assert n == 1


def test_rebuilding_memories_cascades_the_presentation_away(conn, memory_group):
    # §11's atomic swap deletes the groups; the presentation must go with them, or a
    # new memory would inherit a stale feed keyed by a recycled row id.
    save_presentation(conn, _presentation(memory_group))
    replace_memories(conn, 1, [Memory("Other", "d", [1], "sig2")])
    n = conn.execute("SELECT count(*) AS n FROM memory_presentations").fetchone()["n"]
    assert n == 0


def test_group_id_for_album_key_is_the_inverse_of_album_key_for_group(conn, memory_group):
    assert group_id_for_album_key(conn, 1, "memory-0") == memory_group
    assert group_id_for_album_key(conn, 1, "memory-9") is None


def test_group_id_for_album_key_is_owner_scoped(conn, memory_group):
    assert group_id_for_album_key(conn, 2, "memory-0") is None


def test_prune_orphan_audio_deletes_only_unreferenced_blobs(conn, memory_group, tmp_path):
    audio = LocalStorage(tmp_path / "audio")
    audio.write("aa/bb/aabb.wav", b"kept")
    audio.write("ee/ff/eeff.wav", b"orphan")
    save_presentation(conn, _presentation(memory_group, narration_key=None))
    assert prune_orphan_audio(conn, audio) == 1
    assert audio.exists("aa/bb/aabb.wav")
    assert not audio.exists("ee/ff/eeff.wav")


def test_the_same_memory_can_hold_one_presentation_per_language(conn, memory_group):
    save_presentation(conn, _presentation(memory_group, language="en"))
    save_presentation(conn, _presentation(memory_group, language="ru"))
    assert read_presentation(conn, memory_group, "en").language == "en"
    assert read_presentation(conn, memory_group, "ru").language == "ru"
    n = conn.execute("SELECT count(*) AS n FROM memory_presentations").fetchone()["n"]
    assert n == 2


def test_a_rebuild_drops_every_language(conn, memory_group):
    save_presentation(conn, _presentation(memory_group, language="en"))
    save_presentation(conn, _presentation(memory_group, language="ru"))
    replace_memories(conn, 1, [Memory("Other", "d", [1], "sig2")])
    n = conn.execute("SELECT count(*) AS n FROM memory_presentations").fetchone()["n"]
    assert n == 0


def test_film_states_lists_only_languages_with_a_row_in_language_order(conn, memory_group):
    assert film_states(conn, memory_group) == {}
    save_presentation(conn, _presentation(memory_group, language="ru"))
    assert list(film_states(conn, memory_group)) == ["ru"]
    save_presentation(conn, _presentation(memory_group, language="en"))
    assert list(film_states(conn, memory_group)) == ["en", "ru"]


@pytest.mark.parametrize("status, narration_key, error, ready", [
    ("ready", "cc/dd/ccdd.wav", None, True),
    ("ready", None, None, False),
    ("failed", None, "The voice model refused.", False),
    ("running", None, None, False),
])
def test_film_states_reads_the_stored_row(conn, memory_group, status, narration_key, error, ready):
    save_presentation(conn, _presentation(memory_group, status=status, narration_key=narration_key,
                                          error=error))
    state = film_states(conn, memory_group)["en"]
    assert (state.language, state.status, state.ready, state.error) == ("en", status, ready, error)


def test_film_states_carries_the_narrator_of_the_stored_cast(conn, memory_group):
    decisions = {"language": "en", "cast": {"narrator_used": "af_heart", "narrator_chosen_by": "user"}}
    save_presentation(conn, _presentation(memory_group, decisions=decisions))
    assert film_states(conn, memory_group)["en"].narrator == FilmNarrator(
        "af_heart", "af_heart (female, warm)", "user", ())


def _decisions(language="en", **cast) -> dict:
    return {"language": language, "cast": {"narrator_used": "af_heart", **cast}}


def test_the_stored_name_and_label_win():
    narrator = film_narrator(_decisions(narrator_used="saved:7", narrator_name="Grandma",
                                        narrator_label="Grandma (saved voice)"))
    assert (narrator.name, narrator.label) == ("Grandma", "Grandma (saved voice)")


@pytest.mark.parametrize("chosen_by, asked_was_real", [("user", False), ("story", True), ("mood", True)])
def test_who_chose_the_voice_reads_back(chosen_by, asked_was_real):
    narrator = film_narrator(_decisions(narrator_chosen_by=chosen_by, narrator_asked_was_real=asked_was_real))
    assert narrator.chosen_by == chosen_by


def test_a_story_choice_the_story_did_not_really_ask_for_is_the_mood():
    narrator = film_narrator(_decisions(narrator_chosen_by="story", narrator_asked_was_real=False))
    assert narrator.chosen_by == "mood"


@pytest.mark.parametrize("cast, chosen_by", [
    ({"narrator_asked_was_real": True}, "story"),
    ({"narrator_asked_was_real": False}, "mood"),
    ({}, "auto"),
])
def test_a_film_that_did_not_record_who_chose_reads_the_flag(cast, chosen_by):
    assert film_narrator(_decisions(**cast)).chosen_by == chosen_by


def test_an_old_preset_film_is_labelled_from_the_catalog():
    narrator = film_narrator(_decisions())
    assert (narrator.name, narrator.label) == ("af_heart", "af_heart (female, warm)")


def test_an_old_saved_voice_film_reads_a_saved_voice():
    narrator = film_narrator(_decisions(narrator_used="saved:3"))
    assert (narrator.name, narrator.label) == ("a saved voice", "a saved voice")


@pytest.mark.parametrize("decisions", [
    None,
    {},
    {"language": "en"},
    {"language": "en", "cast": {"narrator_used": None}},
])
def test_no_recorded_narrator_is_none(decisions):
    assert film_narrator(decisions) is None


def test_other_voices_list_only_passages_cast_to_another_voice():
    narrator = film_narrator(_decisions(
        model_cast=["", "bm_george", "", "am_adam"],
        passages=[
            {"passage": 1, "asked": "bm_george", "used": "af_heart"},     # rejected or gated: the narrator read it
            {"passage": 2, "asked": "am_adam", "used": "am_adam", "used_label": "am_adam (male, neutral)"},
            {"passage": 4, "asked": "bm_george", "used": "bm_george"},   # an old row: no used_label
            {"passage": 5, "asked": "nobody", "used": None},
        ],
    ))
    assert narrator.others == ((3, "am_adam (male, neutral)"), (5, "bm_george (male, deep)"))


SAVED_CAST = {"narrator_used": "saved:3", "narrator_name": "me", "narrator_label": "me (saved voice)",
              "narrator_chosen_by": "user"}


def test_a_saved_voice_film_names_the_voice_model_that_spoke():
    decisions = {"language": "en", "cast": {**SAVED_CAST, "narrator_model": "voice model v3"},
                 "voice": {"saved": True, "models": {"saved:3": {"version": 3, "sha256": "ab", "state": "loaded"}}}}
    assert film_narrator(decisions).model == "voice model v3"


def test_a_saved_voice_film_made_before_voice_models_says_so():
    decisions = {"language": "en", "cast": SAVED_CAST,
                 "voice": {"saved": True, "conditioning": {"saved:3": "built"}}}
    assert film_narrator(decisions).model == "made from one take, before voice models"


@pytest.mark.parametrize("voice", [
    {"saved": False, "model": "kokoro"},
    None,
])
def test_a_preset_film_names_no_voice_model(voice):
    decisions = _decisions(narrator_chosen_by="user")
    if voice is not None:
        decisions["voice"] = voice
    assert film_narrator(decisions).model is None


def test_a_saved_voice_film_that_failed_before_it_spoke_names_no_voice_model():
    # The cast is stored before the voice turn; `decisions["voice"]` only after the speak.
    assert film_narrator({"language": "en", "cast": SAVED_CAST}).model is None


OWNER = 1


IDEA = "grandma's 80th birthday, make it funny, jazz piano"


OTHER_IDEA = "a quiet walk, slow strings"


MESSY_IDEA = "  grandma's   80th\n\tbirthday,  make it\r\nfunny  "


NORMALISED_IDEA = "grandma's 80th birthday, make it funny"


DESCRIPTION = "Grandma's 80th birthday at the lake house in July."


RUSSIAN = MemoryText(title="День рождения", description="Бабушке исполнилось 80 на даче.")


OLDER = "2026-01-01T10:00:00Z"


NEWER = "2026-02-01T10:00:00Z"


def _memories(conn, *titles: str) -> list[int]:
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER, [
        Memory(title, DESCRIPTION, [1, 2] if n == 0 else [3, 4], "sig", texts={"ru": RUSSIAN})
        for n, title in enumerate(titles)])
    return [int(row["id"]) for row in conn.execute(
        "SELECT id FROM groups WHERE kind = 'memory' ORDER BY id")]


@pytest.fixture
def group(conn) -> int:
    return _memories(conn, "Birthday")[0]


def _stored(conn, group_id: int) -> str | None:
    row = conn.execute("SELECT text FROM memory_ideas WHERE group_id = ?",
                       (group_id,)).fetchone()
    return None if row is None else row["text"]


def _refusal(conn, group_id: int, text: str) -> IdeaTooLong | None:
    try:
        set_idea(conn, group_id, text)
    except IdeaTooLong as refused:
        return refused
    return None


def _film(conn, group_id: int, language: str, idea: object, created_at: str) -> None:
    save_presentation(conn, Presentation(
        group_id=group_id, language=language, signature="sig", timeline={},
        music_key=None, narration_key="n.wav", status="ready", error=None,
        decisions={"story": {"idea": idea}}))
    conn.execute("UPDATE memory_presentations SET created_at = ? WHERE group_id = ?"
                 " AND language = ?", (created_at, group_id, language))


def test_an_idea_is_stored_for_the_memory_and_read_back(conn, group):
    returned = set_idea(conn, group, IDEA)
    assert returned == IDEA
    assert _stored(conn, group) == IDEA
    assert read_idea(conn, group) == IDEA


def test_whitespace_runs_become_single_spaces_and_the_ends_are_trimmed(conn, group):
    returned = set_idea(conn, group, MESSY_IDEA)
    assert returned == NORMALISED_IDEA
    assert _stored(conn, group) == NORMALISED_IDEA


def test_a_new_idea_replaces_the_stored_one(conn, group):
    set_idea(conn, group, IDEA)
    set_idea(conn, group, OTHER_IDEA)
    assert _stored(conn, group) == OTHER_IDEA
    assert conn.execute("SELECT count(*) FROM memory_ideas").fetchone()[0] == 1


@pytest.mark.parametrize("empty", ["", "   \n\t  "], ids=["empty", "whitespace-only"])
def test_an_empty_value_removes_the_stored_idea(conn, group, empty):
    set_idea(conn, group, IDEA)
    assert _stored(conn, group) == IDEA
    assert set_idea(conn, group, empty) == ""
    assert _stored(conn, group) is None
    assert read_idea(conn, group) == ""


def test_an_idea_of_exactly_the_cap_is_stored(conn, group):
    longest = "a" * MAX_IDEA_CHARS
    assert set_idea(conn, group, longest) == longest
    assert _stored(conn, group) == longest


def test_an_idea_over_the_cap_is_refused_with_its_length_and_keeps_the_stored_one(conn, group):
    set_idea(conn, group, IDEA)
    refused = _refusal(conn, group, "a" * (MAX_IDEA_CHARS + 1))
    assert refused is not None, "an idea of 1001 characters was not refused"
    assert MAX_IDEA_CHARS == 1000
    assert refused.length == 1001
    assert _stored(conn, group) == IDEA


def test_the_suggestions_are_the_used_ideas_newest_first_then_the_memorys_plot(conn, group):
    _film(conn, group, "ru", OTHER_IDEA, OLDER)
    _film(conn, group, "en", IDEA, NEWER)
    assert idea_suggestions(conn, group, "en", "") == [
        IdeaSuggestion(kind="used", text=IDEA),
        IdeaSuggestion(kind="used", text=OTHER_IDEA),
        IdeaSuggestion(kind="memory", text=DESCRIPTION),
    ]


def test_the_suggestions_leave_out_the_fields_value_blanks_and_repeats(conn, group):
    _film(conn, group, "en", IDEA, NEWER)
    _film(conn, group, "ru", IDEA, OLDER)
    assert idea_suggestions(conn, group, "en", "") == [
        IdeaSuggestion(kind="used", text=IDEA),
        IdeaSuggestion(kind="memory", text=DESCRIPTION),
    ]
    assert idea_suggestions(conn, group, "en", IDEA) == [
        IdeaSuggestion(kind="memory", text=DESCRIPTION)]


@pytest.mark.parametrize("blank", [None, ""], ids=["null", "empty"])
def test_a_film_with_no_idea_suggests_nothing_of_its_own(conn, group, blank):
    _film(conn, group, "en", blank, NEWER)
    assert idea_suggestions(conn, group, "en", "") == [
        IdeaSuggestion(kind="memory", text=DESCRIPTION)]


def test_the_memorys_plot_is_suggested_in_the_films_language(conn, group):
    assert idea_suggestions(conn, group, "ru", "") == [
        IdeaSuggestion(kind="memory", text=RUSSIAN.description)]


def test_the_idea_survives_retelling_the_memory(conn, group):
    set_idea(conn, group, IDEA)
    rewrite_memory(conn, group, Memory("Retold", "A retold description.", [2, 1], "sig"))
    assert read_idea(conn, group) == IDEA


def test_the_idea_is_removed_with_the_memory_row(conn, group):
    set_idea(conn, group, IDEA)
    assert _stored(conn, group) == IDEA
    replace_memories(conn, OWNER, [Memory("Rebuilt", DESCRIPTION, [1, 2], "sig2")])
    assert _stored(conn, group) is None
    assert conn.execute("SELECT count(*) FROM memory_ideas").fetchone()[0] == 0


def test_each_memory_keeps_its_own_idea(conn):
    first, second = _memories(conn, "Birthday", "Walk")
    set_idea(conn, first, IDEA)
    set_idea(conn, second, OTHER_IDEA)
    assert (read_idea(conn, first), read_idea(conn, second)) == (IDEA, OTHER_IDEA)
