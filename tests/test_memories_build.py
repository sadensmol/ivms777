import json
import logging

import pytest

from albums.memories import MemoriesOrganizer
from albums.memories_build import build_memories, rebuild_memory
from albums.memory_store import Memory, MemoryText, memory_text, read_memories, replace_memories
from feed.notes import add_note, read_notes
from inference.fakes import FakeInferenceClient
from tests.factories import add_photo


def _run(conn, pids, shot):
    for pid in pids:
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=shot.format(pid))


def _keep(title):
    return json.dumps({"action": "answer", "keep": True, "title": title,
                       "description": f"{title}.", "drop_photo_ids": []})


def test_build_writes_one_memory_per_kept_candidate(conn):
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    n = build_memories(conn, FakeInferenceClient([_keep("Beach day")]), "planner", owner_id=1)
    assert n == 1
    assert read_memories(conn, 1)[0].title == "Beach day"


def test_build_is_skipped_when_the_signature_matches(conn):
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    build_memories(conn, FakeInferenceClient([_keep("A")]), "planner", 1)
    # No queued responses: a second build must NOT call the model.
    empty = FakeInferenceClient([])
    n = build_memories(conn, empty, "planner", 1)
    assert n == 1
    assert empty.calls == []


def test_force_rebuilds_even_when_the_signature_matches(conn):
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    build_memories(conn, FakeInferenceClient([_keep("A")]), "planner", 1)
    build_memories(conn, FakeInferenceClient([_keep("B")]), "planner", 1, force=True)
    assert read_memories(conn, 1)[0].title == "B"


def test_build_reports_progress_per_candidate(conn):
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")   # one candidate
    calls: list[tuple[int, int]] = []
    build_memories(conn, FakeInferenceClient([_keep("A")]), "planner", 1,
                   progress=lambda done, total: calls.append((done, total)))
    assert calls[0] == (0, 1)     # starts at 0/total
    assert calls[-1] == (1, 1)    # ends at total/total


def test_stored_memory_shows_up_as_an_album(conn):
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    build_memories(conn, FakeInferenceClient([_keep("Beach day")]), "planner", 1)
    albums = MemoriesOrganizer().organize(conn, owner_id=1)
    assert albums[0].title == "Beach day"
    assert albums[0].cover_id in (1, 2, 3)
    assert albums[0].meta["kind"] == "memory"


def test_one_failing_candidate_does_not_abort_the_whole_rebuild(conn):
    # The rebuild runs on a bare daemon thread (§11), so an exception escaping
    # build_memories killed it outright: "Exception in thread Thread-2". The
    # remaining candidates were never tried and replace_memories never ran, so a
    # single bad cluster left the library with ZERO memories.
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    _run(conn, (4, 5, 6), "2025-09-20T1{}:00:00")

    class FlakyClient:
        """Fails the first candidate, answers the second."""

        def __init__(self):
            self.calls = 0

        def complete(self, *a, **k):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("500 Internal Server Error")
            return _keep("Autumn trip")

    n = build_memories(conn, FlakyClient(), "planner", owner_id=1)
    assert n == 1                                            # the good one survived
    assert [m.title for m in read_memories(conn, 1)] == ["Autumn trip"]


def test_build_logs_candidates_and_kept_counts(conn, caplog):
    # "I clicked and nothing appeared" must be answerable from the terminal.
    _run(conn, (1, 2, 3), "2025-07-12T1{}:00:00")
    with caplog.at_level("WARNING", logger="albums.memories_build"):
        build_memories(conn, FakeInferenceClient([_keep("Beach day")]), "planner", 1, force=True)
    assert "1 candidate" in caplog.text
    assert "kept 1" in caplog.text


def test_albums_logs_also_land_in_the_memories_log_file(tmp_path):
    import logging

    from web.app import log_albums_to

    path = tmp_path / "memories.log"
    handlers = log_albums_to(path)
    try:
        logging.getLogger("albums.compose").warning("candidate skipped: keep=false")
    finally:
        for handler in handlers:
            logging.getLogger("albums").removeHandler(handler)
            handler.close()
    assert "candidate skipped: keep=false" in path.read_text()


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
