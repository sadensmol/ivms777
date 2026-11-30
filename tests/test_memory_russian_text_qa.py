"""TECH-66 AC6–AC8: the memory build and the Retell of one memory also write the
memory's title and description in Russian (design §11, §13.2)."""

import json
import logging

import pytest

from albums.memories_build import build_memories, rebuild_memory
from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from feed.notes import add_note, read_notes
from tests.factories import add_photo

OWNER = 1
MODEL = "planner"
AGENT_PROMPT_START = "You are remembering ONE memory"

BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
BEACH_RU = MemoryText(title="День на пляже", description="Тёплый день у воды.")
AUTUMN = "Autumn trip"
AUTUMN_TEXT = "Leaves everywhere in the park."
AUTUMN_RU = MemoryText(title="Осенняя поездка", description="Листья повсюду в парке.")
WOODS = "A rainy day in the woods"
WOODS_TEXT = "We were out in the woods, and it was raining pretty hard."
WOODS_RU = MemoryText(title="Дождливый день в лесу",
                      description="Мы были в лесу, и шёл сильный дождь.")


class ScriptedModel:
    """The inference client as the build sees it: the memory agent answers by the photos
    in its prompt; any other call is the Russian text call, answered by the English title
    it carries. `russian[title]` is a reply string or an exception to raise."""

    def __init__(self, agent: dict[int, tuple[str, str]], russian: dict[str, object]) -> None:
        self.agent = agent
        self.russian = russian
        self.agent_calls = 0
        self.text_prompts: list[str] = []

    def complete(self, model, messages, **_kwargs) -> str:
        prompt = "\n".join(str(message.get("content", "")) for message in messages)
        if prompt.startswith(AGENT_PROMPT_START):
            self.agent_calls += 1
            for first_photo, (title, description) in self.agent.items():
                if f"[{first_photo}]" in prompt:
                    return json.dumps({"action": "answer", "keep": True, "title": title,
                                       "description": description, "drop_photo_ids": []})
            return json.dumps({"action": "answer", "keep": False})
        self.text_prompts.append(prompt)
        for title, reply in self.russian.items():
            if title in prompt:
                if isinstance(reply, Exception):
                    raise reply
                return str(reply)
        raise RuntimeError("no scripted Russian reply for this prompt")


def _russian_reply(text: MemoryText, **extra: object) -> str:
    return json.dumps({"title": text.title, "description": text.description, **extra},
                      ensure_ascii=False)


def _photos(conn, pids, shot: str) -> None:
    for pid in pids:
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=shot.format(pid))


def _two_clusters(conn) -> None:
    _photos(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    _photos(conn, (4, 5, 6), "2025-09-20T1{}:00:00")


def _group(conn, title: str) -> int:
    row = conn.execute("SELECT id FROM groups WHERE kind = 'memory' AND name = ?",
                       (title,)).fetchone()
    assert row is not None, f"no memory titled {title!r}"
    return int(row["id"])


def _agent() -> dict[int, tuple[str, str]]:
    return {1: (BEACH, BEACH_TEXT), 4: (AUTUMN, AUTUMN_TEXT)}


# --- AC6: the build stores a Russian title and description ---------------------------


def test_the_build_stores_a_russian_title_and_description_for_each_kept_memory(conn):
    _two_clusters(conn)
    model = ScriptedModel(_agent(), {BEACH: _russian_reply(BEACH_RU),
                                     AUTUMN: _russian_reply(AUTUMN_RU)})

    assert build_memories(conn, model, MODEL, OWNER) == 2

    assert memory_text(conn, _group(conn, BEACH), "ru") == BEACH_RU
    assert memory_text(conn, _group(conn, AUTUMN), "ru") == AUTUMN_RU


def test_the_build_makes_one_russian_call_per_kept_memory(conn):
    _two_clusters(conn)
    model = ScriptedModel(_agent(), {BEACH: _russian_reply(BEACH_RU),
                                     AUTUMN: _russian_reply(AUTUMN_RU)})

    build_memories(conn, model, MODEL, OWNER)

    assert model.agent_calls == 2
    assert len(model.text_prompts) == 2
    assert sum(BEACH in prompt for prompt in model.text_prompts) == 1
    assert sum(AUTUMN in prompt for prompt in model.text_prompts) == 1


def test_a_russian_reply_with_an_extra_key_still_stores_both_texts(conn):
    _photos(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    model = ScriptedModel({1: (BEACH, BEACH_TEXT)},
                          {BEACH: _russian_reply(BEACH_RU, note="переведено")})

    build_memories(conn, model, MODEL, OWNER)

    assert memory_text(conn, _group(conn, BEACH), "ru") == BEACH_RU


# --- AC8: a failed Russian call costs no memory --------------------------------------


@pytest.mark.parametrize("failure", [
    pytest.param(RuntimeError("500 Internal Server Error"), id="raises"),
    pytest.param("this is not json at all", id="junk"),
    pytest.param(json.dumps({"title": "День на пляже"}, ensure_ascii=False),
                 id="no-description"),
    pytest.param(json.dumps({"description": "Тёплый день у воды."}, ensure_ascii=False),
                 id="no-title"),
    pytest.param(json.dumps({"title": "  ", "description": ""}), id="blank"),
    pytest.param(json.dumps({"title": 5, "description": ["x"]}), id="wrong-types"),
])
def test_a_failed_russian_call_keeps_the_memory_in_english_and_the_build_goes_on(
    conn, caplog, failure,
):
    _two_clusters(conn)
    model = ScriptedModel(_agent(), {BEACH: failure, AUTUMN: _russian_reply(AUTUMN_RU)})

    with caplog.at_level(logging.WARNING):
        kept = build_memories(conn, model, MODEL, OWNER)

    assert kept == 2
    assert memory_text(conn, _group(conn, BEACH), "ru") == MemoryText(BEACH, BEACH_TEXT)
    assert memory_text(conn, _group(conn, AUTUMN), "ru") == AUTUMN_RU
    warned = [record.getMessage() for record in caplog.records
              if record.levelno >= logging.WARNING and BEACH in record.getMessage()]
    assert warned, "no warning names the memory whose Russian text failed"


# --- AC7: a Retell replaces the Russian text and keeps the notes ---------------------


def _stored_memory(conn, texts: dict[str, MemoryText]) -> int:
    _photos(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [1, 2, 3], "sig",
                                          kind="theme", texts=texts)])
    return _group(conn, BEACH)


def test_a_retell_replaces_the_russian_text_and_keeps_the_notes(conn):
    group_id = _stored_memory(conn, {"ru": BEACH_RU})
    add_note(conn, group_id, 4.0, "That was grandma's umbrella.")
    model = ScriptedModel({1: (WOODS, WOODS_TEXT)}, {WOODS: _russian_reply(WOODS_RU)})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert memory_text(conn, group_id, "ru") == WOODS_RU
    assert [note.text for note in read_notes(conn, group_id)] == [
        "That was grandma's umbrella."]
    params = json.loads(conn.execute("SELECT params FROM groups WHERE id = ?",
                                     (group_id,)).fetchone()["params"])
    assert params["signature"] == "sig"
    assert params["kind"] == "theme"


def test_a_retell_of_a_memory_without_russian_text_gives_it_one(conn):
    group_id = _stored_memory(conn, {})
    model = ScriptedModel({1: (WOODS, WOODS_TEXT)}, {WOODS: _russian_reply(WOODS_RU)})

    rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert memory_text(conn, group_id, "ru") == WOODS_RU


def test_a_retell_the_agent_refuses_keeps_the_old_russian_text(conn):
    group_id = _stored_memory(conn, {"ru": BEACH_RU})
    model = ScriptedModel({}, {})

    assert rebuild_memory(conn, model, MODEL, OWNER, group_id) is None

    assert memory_text(conn, group_id, "ru") == BEACH_RU
    assert model.text_prompts == []
