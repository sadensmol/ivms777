"""TECH-69 AC1–AC5: a film build in a language writes the memory's title and description
in that language when the memory has none, and stores them with the memory (§11)."""

import json
import logging
from collections.abc import Callable

import pytest

from albums.compose import ensure_memory_text
from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from tests.factories import add_photo

OWNER = 1
MODEL = "planner"
MISSING_GROUP = 999

TITLE = "A rainy day in the woods"
DESCRIPTION = "We were out in the woods, and it was raining pretty hard."
ENGLISH = MemoryText(title=TITLE, description=DESCRIPTION)
RUSSIAN = MemoryText(title="Дождливый день в лесу",
                     description="Мы были в лесу, и шёл сильный дождь.")
RETOLD_TITLE = "Mushrooms after the rain"
RETOLD_DESCRIPTION = "The rain stopped and we picked mushrooms."


def _reply(text: MemoryText) -> str:
    return json.dumps({"title": text.title, "description": text.description},
                      ensure_ascii=False)


class FakeTextModel:
    """The inference client the film job hands over. Each call takes the next reply (the
    last one repeats); a reply is the model's answer, or an exception the call raises.
    `during_call` runs inside the call, as another writer would while the model works."""

    def __init__(self, *replies: object, during_call: Callable[[], None] | None = None):
        self.replies = list(replies)
        self.during_call = during_call
        self.prompts: list[str] = []

    def complete(self, model, messages, **_kwargs) -> str:
        self.prompts.append("\n".join(str(message.get("content", "")) for message in messages))
        if self.during_call is not None:
            self.during_call()
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return str(reply)


def _memory(conn, texts: dict[str, MemoryText]) -> int:
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, OWNER, [Memory(TITLE, DESCRIPTION, [1, 2, 3], "sig", kind="theme",
                                          texts=texts)])
    return int(conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"])


def _row(conn, group_id: int) -> tuple[str, str, dict]:
    row = conn.execute("SELECT name, description, params FROM groups WHERE id = ?",
                       (group_id,)).fetchone()
    return row["name"], row["description"], json.loads(row["params"] or "{}")


# --- AC1: a memory without Russian text gets it written and stored --------------------


def test_a_memory_without_russian_text_gets_it_written_from_the_english_one(conn):
    group_id = _memory(conn, {})
    model = FakeTextModel(_reply(RUSSIAN))

    written = ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert written == RUSSIAN
    assert memory_text(conn, group_id, "ru") == RUSSIAN
    assert len(model.prompts) == 1
    assert TITLE in model.prompts[0]
    assert DESCRIPTION in model.prompts[0]


def test_the_written_russian_text_is_stored_beside_the_other_settings(conn):
    group_id = _memory(conn, {})

    ensure_memory_text(conn, FakeTextModel(_reply(RUSSIAN)), MODEL, group_id, "ru")

    name, description, params = _row(conn, group_id)
    assert params.get("texts", {}).get("ru") == {"title": RUSSIAN.title,
                                                 "description": RUSSIAN.description}
    assert params["signature"] == "sig"
    assert params["kind"] == "theme"
    assert (name, description) == (TITLE, DESCRIPTION)


def test_a_group_that_is_not_a_memory_is_refused_without_a_call(conn):
    model = FakeTextModel(_reply(RUSSIAN))

    with pytest.raises(LookupError):
        ensure_memory_text(conn, model, MODEL, MISSING_GROUP, "ru")

    assert model.prompts == []


# --- AC2: a stored Russian text is kept and costs no call ------------------------------


def test_a_stored_russian_text_is_returned_without_a_call(conn):
    group_id = _memory(conn, {"ru": RUSSIAN})
    before = _row(conn, group_id)
    model = FakeTextModel(_reply(MemoryText(title="Другое", description="Другое.")))

    written = ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert written == RUSSIAN
    assert model.prompts == []
    assert _row(conn, group_id) == before


def test_a_second_russian_build_reads_the_stored_text_and_makes_no_new_call(conn):
    group_id = _memory(conn, {})
    model = FakeTextModel(_reply(RUSSIAN))

    first = ensure_memory_text(conn, model, MODEL, group_id, "ru")
    second = ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert (first, second) == (RUSSIAN, RUSSIAN)
    assert len(model.prompts) == 1


# --- AC3: an English film makes no call and changes no text ----------------------------


def test_an_english_film_reads_the_english_text_without_a_call(conn):
    group_id = _memory(conn, {})
    before = _row(conn, group_id)
    model = FakeTextModel(_reply(RUSSIAN))

    written = ensure_memory_text(conn, model, MODEL, group_id, "en")

    assert written == ENGLISH
    assert model.prompts == []
    assert _row(conn, group_id) == before


def test_an_english_film_of_a_memory_with_russian_text_still_reads_english(conn):
    group_id = _memory(conn, {"ru": RUSSIAN})
    before = _row(conn, group_id)
    model = FakeTextModel(_reply(RUSSIAN))

    written = ensure_memory_text(conn, model, MODEL, group_id, "en")

    assert written == ENGLISH
    assert model.prompts == []
    assert _row(conn, group_id) == before


# --- AC4: a failed call keeps the English text, stores nothing, and is retried ---------


@pytest.mark.parametrize("failure", [
    pytest.param(RuntimeError("500 Internal Server Error"), id="raises"),
    pytest.param("this is not json at all", id="junk"),
    pytest.param(json.dumps({"title": RUSSIAN.title}, ensure_ascii=False), id="no-description"),
    pytest.param(json.dumps({"description": RUSSIAN.description}, ensure_ascii=False),
                 id="no-title"),
    pytest.param(json.dumps({"title": "  ", "description": ""}), id="blank"),
])
def test_a_failed_call_returns_the_english_text_stores_nothing_and_warns(
    conn, caplog, failure,
):
    group_id = _memory(conn, {})
    before = _row(conn, group_id)
    model = FakeTextModel(failure)

    with caplog.at_level(logging.WARNING):
        written = ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert written == ENGLISH
    assert len(model.prompts) == 1
    assert _row(conn, group_id) == before
    assert "texts" not in _row(conn, group_id)[2]
    warned = [record.getMessage() for record in caplog.records
              if record.levelno >= logging.WARNING and TITLE in record.getMessage()]
    assert warned, "no warning names the memory whose Russian text failed"


def test_the_next_russian_build_after_a_failed_call_tries_again_and_stores(conn):
    group_id = _memory(conn, {})
    model = FakeTextModel(RuntimeError("500 Internal Server Error"), _reply(RUSSIAN))

    first = ensure_memory_text(conn, model, MODEL, group_id, "ru")
    second = ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert first == ENGLISH
    assert second == RUSSIAN
    assert len(model.prompts) == 2
    assert memory_text(conn, group_id, "ru") == RUSSIAN


# --- AC5: a Retell during the call is never overwritten --------------------------------


def _retell(conn, group_id: int, title: str, description: str) -> Callable[[], None]:
    def retell() -> None:
        conn.execute("UPDATE groups SET name = ?, description = ? WHERE id = ?",
                     (title, description, group_id))
    return retell


def test_a_retell_during_the_call_keeps_the_russian_text_of_the_old_words_out(conn):
    group_id = _memory(conn, {})
    model = FakeTextModel(_reply(RUSSIAN), during_call=_retell(
        conn, group_id, RETOLD_TITLE, RETOLD_DESCRIPTION))

    ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert len(model.prompts) == 1
    assert "texts" not in _row(conn, group_id)[2]
    assert memory_text(conn, group_id, "ru") == MemoryText(RETOLD_TITLE, RETOLD_DESCRIPTION)


def test_a_retell_that_changes_only_the_description_also_keeps_the_text_out(conn):
    group_id = _memory(conn, {})
    model = FakeTextModel(_reply(RUSSIAN), during_call=_retell(
        conn, group_id, TITLE, RETOLD_DESCRIPTION))

    ensure_memory_text(conn, model, MODEL, group_id, "ru")

    assert len(model.prompts) == 1
    assert "texts" not in _row(conn, group_id)[2]
    assert memory_text(conn, group_id, "ru") == MemoryText(TITLE, RETOLD_DESCRIPTION)
