"""TECH-66 run decision: a Retell whose Russian call fails drops the old Russian text,
keeps the retold memory in English, logs a warning, and keeps the notes."""

import json
import logging

from albums.memories_build import rebuild_memory
from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from feed.notes import add_note, read_notes
from tests.test_memory_russian_text_qa import (
    BEACH,
    BEACH_RU,
    BEACH_TEXT,
    MODEL,
    OWNER,
    WOODS,
    WOODS_TEXT,
    ScriptedModel,
    _group,
    _photos,
)

NOTE = "That was grandma's umbrella."


def test_a_retell_whose_russian_call_fails_drops_the_old_russian_text(conn, caplog):
    _photos(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [1, 2, 3], "sig", kind="theme",
                                          texts={"ru": BEACH_RU})])
    group_id = _group(conn, BEACH)
    add_note(conn, group_id, 4.0, NOTE)
    model = ScriptedModel({1: (WOODS, WOODS_TEXT)},
                          {WOODS: RuntimeError("500 Internal Server Error")})

    with caplog.at_level(logging.WARNING):
        retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert memory_text(conn, group_id, "ru") == MemoryText(WOODS, WOODS_TEXT)
    assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
    params = json.loads(conn.execute("SELECT params FROM groups WHERE id = ?",
                                     (group_id,)).fetchone()["params"])
    assert "texts" not in params
    assert (params["signature"], params["kind"]) == ("sig", "theme")
    assert any(record.levelno >= logging.WARNING and WOODS in record.getMessage()
               for record in caplog.records)
