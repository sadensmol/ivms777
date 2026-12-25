import json
import logging
import re
from collections.abc import Callable

import pytest

from albums.compose import (
    MAX_CAPTION_CHARS,
    MAX_SUMMARY_PHOTOS,
    compose_memory,
    ensure_memory_text,
    write_memory_text,
)
from albums.memory_store import Memory, MemoryText, memory_text, replace_memories
from albums.seeds import Candidate
from inference.fakes import FakeInferenceClient
from tests.factories import add_photo

_ANSWER = json.dumps({
    "action": "answer", "keep": True, "title": "A day",
    "description": "A day out.", "drop_photo_ids": [],
})


def _photo(conn, pid, **cols):
    return add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                     caption=cols.pop("caption", "a photo"), **cols)


def test_a_kept_candidate_becomes_a_named_described_memory(conn):
    for pid in (1, 2, 3):
        _photo(conn, pid, shot_at="1999-11-22T20:00:00")
    client = FakeInferenceClient([json.dumps({
        "action": "answer", "keep": True,
        "title": "Family night in Ontario",
        "description": "A family having fun, 22 Nov 1999.",
        "drop_photo_ids": [],
    })])
    memory = compose_memory(conn, client, "planner", owner_id=1,
                            candidate=Candidate([1, 2, 3]), signature="sig")
    assert isinstance(memory, Memory)
    assert memory.title == "Family night in Ontario"
    assert memory.photo_ids == [1, 2, 3]
    assert memory.signature == "sig"


def test_a_skipped_candidate_returns_none(conn):
    for pid in (1, 2, 3):
        _photo(conn, pid)
    client = FakeInferenceClient([json.dumps(
        {"action": "answer", "keep": False, "title": "", "description": "", "drop_photo_ids": []}
    )])
    assert compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s") is None


def test_dropped_outliers_are_removed_from_the_memory(conn):
    for pid in (1, 2, 3, 4):
        _photo(conn, pid)
    client = FakeInferenceClient([json.dumps({
        "action": "answer", "keep": True, "title": "Beach day",
        "description": "An afternoon by the water.", "drop_photo_ids": [4],
    })])
    memory = compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3, 4]), signature="s")
    assert 4 not in memory.photo_ids
    assert memory.photo_ids == [1, 2, 3]


def test_the_agent_can_request_context_then_answer(conn):
    for pid in (1, 2, 3):
        _photo(conn, pid)
    client = FakeInferenceClient([
        json.dumps({"action": "expand", "tool": "similar", "photo_id": 1}),
        json.dumps({"action": "answer", "keep": True, "title": "T",
                    "description": "d.", "drop_photo_ids": []}),
    ])
    memory = compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]),
                            signature="s", max_rounds=3)
    assert memory is not None
    # one expand round, the answer, then the memory's Russian text (§11)
    assert len(client.calls) == 3


def test_a_drop_list_that_would_empty_a_kept_memory_is_ignored(conn):
    # keep=true with a title and story, yet every id in drop_photo_ids: the model
    # contradicted itself (seen live with 6 undated forest photos). The keep wins.
    for pid in range(1, 7):
        _photo(conn, pid)
    client = FakeInferenceClient([json.dumps({
        "action": "answer", "keep": True, "title": "A trip to the woods",
        "description": "Out in the forest.", "drop_photo_ids": [1, 2, 3, 4, 5, 6],
        "order": [1],
    })])
    memory = compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3, 4, 5, 6]),
                            signature="s")
    assert memory is not None
    assert sorted(memory.photo_ids) == [1, 2, 3, 4, 5, 6]


def test_a_drop_list_leaving_one_photo_is_ignored(conn):
    for pid in (1, 2):
        _photo(conn, pid)
    client = FakeInferenceClient([json.dumps({
        "action": "answer", "keep": True, "title": "T", "description": "d.",
        "drop_photo_ids": [2],
    })])
    memory = compose_memory(conn, client, "planner", 1, Candidate([1, 2]), signature="s")
    assert memory is not None and memory.photo_ids == [1, 2]


def test_a_single_photo_candidate_is_still_skipped(conn):
    _photo(conn, 1)
    client = FakeInferenceClient([json.dumps({
        "action": "answer", "keep": True, "title": "T", "description": "d.",
        "drop_photo_ids": [],
    })])
    assert compose_memory(conn, client, "planner", 1, Candidate([1]), signature="s") is None


def test_unusable_model_output_is_skipped_not_raised(conn):
    for pid in (1, 2, 3):
        _photo(conn, pid)
    client = FakeInferenceClient(["not json at all"])
    assert compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s") is None


def test_a_huge_cluster_is_capped_so_the_prompt_fits_the_context(conn):
    # A seed candidate is every photo in a time/place cluster and has no upper
    # bound. Unbounded, ~40 tokens per line overran the jetson's 2048-token
    # context and llama-server rejected the whole request with a 500
    # ("request (3326 tokens) exceeds the available context size"), which used to
    # abort the entire rebuild. Regression for that.
    ids = list(range(1, 81))
    for pid in ids:
        _photo(conn, pid, shot_at="2025-07-12T10:00:00")
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate(ids), signature="s")

    prompt = client.calls[0][1][1]["content"]
    listed = [line for line in prompt.splitlines() if line.startswith("[")]
    assert len(listed) == MAX_SUMMARY_PHOTOS
    # The agent must know the cluster is bigger than what it can see, or it judges
    # coherence on a partial view believing it is the whole.
    assert "+56 more photos in this cluster" in prompt


def test_all_photos_stay_in_the_memory_even_when_the_prompt_is_capped(conn):
    # The cap is a PROMPT limit, not a memory limit — capping what the agent reads
    # must not silently shrink the memory it produces.
    ids = list(range(1, 81))
    for pid in ids:
        _photo(conn, pid, shot_at="2025-07-12T10:00:00")
    memory = compose_memory(conn, FakeInferenceClient([_ANSWER]), "planner", 1,
                            Candidate(ids), signature="s")
    assert memory is not None
    assert memory.photo_ids == ids


def test_an_overlong_caption_is_clipped(conn):
    _photo(conn, 1, caption="x" * 5000, shot_at="2025-07-12T10:00:00")
    for pid in (2, 3):
        _photo(conn, pid, shot_at="2025-07-12T10:00:00")
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")
    assert "x" * (MAX_CAPTION_CHARS + 1) not in client.calls[0][1][1]["content"]


def _facet(conn, photo_id, key, value):
    conn.execute(
        "INSERT INTO photo_facets(photo_id, key, value_text) VALUES (?, ?, ?)",
        (photo_id, key, value),
    )


def test_the_summary_names_the_place_instead_of_coordinates(conn):
    # Fed "41.84,43.39" the model wrote "Activities in a location" and put raw
    # coordinates in the description. The facets stage already knows the name.
    for pid in (1, 2, 3):
        _photo(conn, pid, shot_at="2023-12-01T12:00:00", gps_lat=41.84, gps_lon=43.39)
        _facet(conn, pid, "place_city", "Borjomi")
        _facet(conn, pid, "place_country", "Georgia")
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")

    prompt = client.calls[0][1][1]["content"]
    assert "Borjomi, Georgia" in prompt
    assert "41.84" not in prompt and "43.39" not in prompt


def test_a_photo_without_a_place_name_never_leaks_its_coordinates(conn):
    # GPS but no resolved facet (ingested before the place backfill): the agent gets
    # nothing rather than a number it would copy into the story.
    for pid in (1, 2):
        _photo(conn, pid, shot_at="2023-12-01T12:00:00", gps_lat=41.84, gps_lon=43.39)
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate([1, 2]), signature="s")

    prompt = client.calls[0][1][1]["content"]
    assert "place unknown" in prompt
    assert "41.84" not in prompt


def _tag(conn, photo_id, dimension, label, score=0.9):
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES (?, ?)", (dimension, label))
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = ? AND label = ?", (dimension, label)
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, ?, 'model')",
        (photo_id, tag_id, score),
    )


def test_the_summary_carries_the_when_where_and_camera_of_the_cluster(conn):
    # The captions say what is in the frame; EXIF says what the day was.
    for pid in (1, 2):
        _photo(conn, pid, shot_at="2023-11-05T15:21:57")
        _facet(conn, pid, "place_city", "Tbilisi")
        _facet(conn, pid, "weekday", "Sunday")
        _facet(conn, pid, "time_of_day", "afternoon")
        _facet(conn, pid, "camera_model", "iPhone SE (2nd generation)")
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate([1, 2]), signature="s")

    prompt = client.calls[0][1][1]["content"]
    assert "When: 2023-11-05, Sunday, afternoon" in prompt
    assert "Where: Tbilisi" in prompt
    assert "Camera: iPhone SE (2nd generation)" in prompt


def test_technical_tags_never_reach_the_story(conn):
    # "sharp"/"pastel" describe the picture, not the day — the model wrote them into
    # the prose ("a moment filled with sharp, joyful holiday cheer").
    for pid in (1, 2):
        _photo(conn, pid, shot_at="2023-12-25T10:00:00")
        _tag(conn, pid, "quality", "sharp", 0.99)
        _tag(conn, pid, "palette", "pastel", 0.98)
        _tag(conn, pid, "occasion", "christmas", 0.5)
    client = FakeInferenceClient([_ANSWER])
    compose_memory(conn, client, "planner", 1, Candidate([1, 2]), signature="s")

    prompt = client.calls[0][1][1]["content"]
    assert "christmas" in prompt
    assert "sharp" not in prompt and "pastel" not in prompt


def test_a_failing_model_call_skips_the_candidate_instead_of_raising(conn):
    # The catch used to list only the parse errors, so an httpx.HTTPStatusError (a
    # 500 from /text/complete) escaped compose_memory, propagated through
    # build_memories, and KILLED the daemon rebuild thread — one bad cluster and
    # nothing at all was stored.
    for pid in (1, 2, 3):
        _photo(conn, pid)

    class Exploding:
        def complete(self, *a, **k):
            raise RuntimeError("500 Internal Server Error")

    assert compose_memory(conn, Exploding(), "planner", 1,
                          Candidate([1, 2, 3]), signature="s") is None


def test_a_skipped_candidate_logs_why_with_the_model_reply(conn, caplog):
    # A rebuild that keeps nothing must say why — the reply is otherwise invisible.
    for pid in (1, 2, 3):
        _photo(conn, pid)
    reply = json.dumps({"action": "answer", "keep": False})
    client = FakeInferenceClient([reply])
    with caplog.at_level("WARNING", logger="albums.compose"):
        compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")
    assert "keep=false" in caplog.text
    assert reply in caplog.text


def test_an_unparseable_reply_is_logged_verbatim(conn, caplog):
    for pid in (1, 2, 3):
        _photo(conn, pid)
    client = FakeInferenceClient(["Sure! Here is a memory about the forest."])
    with caplog.at_level("WARNING", logger="albums.compose"):
        compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")
    assert "unparseable" in caplog.text
    assert "Here is a memory about the forest" in caplog.text


def test_an_answer_missing_its_description_logs_why(conn, caplog):
    for pid in (1, 2, 3):
        _photo(conn, pid)
    client = FakeInferenceClient([json.dumps(
        {"action": "answer", "keep": True, "title": "Forest", "drop_photo_ids": []}
    )])
    with caplog.at_level("WARNING", logger="albums.compose"):
        compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")
    assert "description" in caplog.text


ANSWER = json.dumps({"action": "answer", "keep": True, "title": "Lake house, July",
                     "description": "Grandma's 80th birthday at the lake house.",
                     "drop_photo_ids": []})


TOLD_STORY = ("telling a friend", "write like a person")


class RecordingClient:
    """Answers every call with `reply` and keeps each call's system message."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.systems: list[str] = []

    def complete(self, model, messages, **_kwargs) -> str:
        self.systems.append(next((str(m["content"]) for m in messages
                                  if m.get("role") == "system"), ""))
        return self.reply


def _agent_prompt(conn) -> str:
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="a photo", shot_at="2025-07-12T10:00:00")
    client = RecordingClient(ANSWER)
    memory = compose_memory(conn, client, "planner", 1, Candidate([1, 2, 3]), signature="s")
    assert memory is not None
    return client.systems[0]


def _text_prompt() -> str:
    client = RecordingClient(json.dumps({"title": "Дача", "description": "Юбилей."},
                                        ensure_ascii=False))
    write_memory_text(client, "planner", "Lake house", "A birthday.", "ru")
    assert client.systems, "the Russian text call was never made"
    return client.systems[0]


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{word}", text, re.IGNORECASE) is not None


def test_the_memory_prompt_asks_for_what_holds_the_photographs_together(conn):
    prompt = _agent_prompt(conn).casefold()
    assert "thread" in prompt
    assert "occasion" in prompt
    assert _has_word(prompt, "place") or _has_word(prompt, "where")
    assert _has_word(prompt, "time") or _has_word(prompt, "when")


def test_the_memory_prompt_asks_for_no_told_story_and_no_feelings(conn):
    prompt = _agent_prompt(conn).casefold()
    for phrase in TOLD_STORY:
        assert phrase not in prompt, phrase
    assert "only what is really there" in prompt


def test_the_russian_text_prompt_drops_the_voice_of_a_person_telling_a_friend():
    prompt = _text_prompt().casefold()
    assert "telling a friend" not in prompt
    assert "russian" in prompt
    assert "add nothing" in prompt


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
