"""TECH-68 AC11 — Organize describes what holds a memory's photographs together, in plain
words, and tells no story (design §11). The prompts are read from the calls the model
receives."""

import json
import re

from albums.compose import compose_memory, write_memory_text
from albums.seeds import Candidate
from tests.factories import add_photo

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
