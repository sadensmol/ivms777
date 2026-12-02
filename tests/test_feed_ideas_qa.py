"""TECH-68 — the film's idea is stored per memory, capped, and suggested again (design §6,
§11.1). Storage is checked against the `memory_ideas` rows themselves."""

import pytest

from albums.memory_store import Memory, MemoryText, replace_memories, rewrite_memory
from feed.ideas import (
    MAX_IDEA_CHARS,
    IdeaSuggestion,
    IdeaTooLong,
    idea_suggestions,
    read_idea,
    set_idea,
)
from feed.store import Presentation, save_presentation
from tests.factories import add_photo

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


# --- AC2: the idea is stored, normalised, and cleared by an empty value ---------------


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


# --- AC3: at most 1000 characters -------------------------------------------------------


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


# --- AC9: the suggestions -----------------------------------------------------------------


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


# --- AC10: the idea belongs to the memory ------------------------------------------------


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
