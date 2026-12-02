"""TECH-63 QA: chat counts, finds and describes photos by person (AC8-AC12)."""

import json
import re

import pytest
from fastapi.testclient import TestClient

from chat.agent import agentic_gather, direct_answer, search_library
from chat.context import build_context
from chat.prefs import set_prefs
from config import Settings
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from inference.fakes import FakeInferenceClient
from inference.prompts import GUARDRAIL_REFUSAL
from tests.factories import add_face, add_face_group, add_person, add_photo
from web.app import create_app

OWNER = 1
FACE_VECTOR = (1.0, 0.0, 0.0, 0.0)
SEARCH_LIMIT = 12
ROUTE_NONE = json.dumps({"tool": "none", "query": None})
ANSWER = json.dumps({"action": "answer", "query": None, "grain": None})


def _photo(conn, photo_id: int, shot_at: str, **columns: object) -> None:
    add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
              shot_at=shot_at, **columns)


def _person(conn, name: str, photo_ids: list[int]) -> int:
    person_id = add_person(conn, name=name)
    group_id = add_face_group(conn, person_id=person_id)
    for photo_id in photo_ids:
        add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)
    return person_id


def _vector(conn, photo_id: int, word: str) -> None:
    write_vector(conn, photo_id, FakeEmbedder().embed_texts([word])[0])


def _photo_ids(text: str) -> list[int]:
    return [int(pid) for pid in re.findall(r"\[photo:(\d+)\]", text)]


@pytest.fixture
def counted(conn):
    """Anna in 1, 2, 3; Bob in 3, 4; photo 5 has no face but its caption names Anna."""
    for photo_id in range(1, 6):
        _photo(conn, photo_id, f"2025-0{photo_id}-01T10:00:00")
    conn.execute("UPDATE photos SET caption = 'Anna at the lake' WHERE id = 5")
    _person(conn, "Anna", [1, 2, 3])
    _person(conn, "Bob", [3, 4])
    _person(conn, "Carl", [])
    return conn


@pytest.fixture
def anna_library(conn):
    """Anna in 14 photos with no image vector, 101 the oldest; Bob in 201 and 202, which
    have image vectors; Carl in no photo."""
    anna_photos = list(range(101, 115))
    for day, photo_id in enumerate(anna_photos, start=1):
        _photo(conn, photo_id, f"2024-01-{day:02d}T10:00:00")
    for photo_id in (201, 202):
        _photo(conn, photo_id, "2024-02-01T10:00:00")
        _vector(conn, photo_id, "dog")
    _person(conn, "Anna", anna_photos)
    _person(conn, "Bob", [201, 202])
    _person(conn, "Carl", [])
    return conn


NEWEST_ANNA = list(range(114, 100, -1))


def test_direct_count_of_a_person_counts_the_photos_that_hold_them(counted):
    assert direct_answer(counted, OWNER, "how many photos of Anna") == (
        "You have 3 photo(s) of Anna.")


def test_direct_count_of_two_people_counts_photos_holding_both(counted):
    answer = direct_answer(counted, OWNER, "how many photos of Anna and Bob")

    assert answer is not None and answer.startswith("You have 1 photo(s) of ")
    assert "Anna" in answer and "Bob" in answer


def test_chat_search_of_only_a_name_grounds_on_the_persons_newest_photos(anna_library):
    found = search_library(anna_library, FakeEmbedder(), OWNER, "show me photos of Anna")

    assert found == NEWEST_ANNA[:SEARCH_LIMIT]


def test_chat_search_ranks_the_image_match_for_the_rest_first_then_the_newest(anna_library):
    _vector(anna_library, 101, "beach")

    found = search_library(
        anna_library, FakeEmbedder(), OWNER, "show me photos of Anna at the beach")

    assert found == [101, *NEWEST_ANNA[:SEARCH_LIMIT - 1]]


def test_chat_search_for_a_person_with_no_photo_finds_nothing(anna_library):
    assert search_library(anna_library, FakeEmbedder(), OWNER, "show me photos of Carl") == []


def test_agentic_search_tool_returns_only_the_persons_photos(anna_library):
    client = FakeInferenceClient(responses=[
        json.dumps({"action": "search", "query": "Anna", "grain": None}), ANSWER])

    block, grounded = agentic_gather(
        anna_library, FakeEmbedder(), client, "fake", OWNER, "show me Anna")

    found = _photo_ids(block)
    assert grounded and found
    assert len(found) <= SEARCH_LIMIT
    assert found == NEWEST_ANNA[:len(found)]


def test_agentic_count_tool_counts_a_persons_photos(counted):
    client = FakeInferenceClient(responses=[
        json.dumps({"action": "count_photos", "query": "Anna", "grain": None}), ANSWER])

    block, _ = agentic_gather(counted, FakeEmbedder(), client, "fake", OWNER, "how many of Anna")

    assert re.search(r"\bcount: 3 photo\(s\)", block), block


def test_agentic_count_tool_counts_photos_holding_both_people(counted):
    client = FakeInferenceClient(responses=[
        json.dumps({"action": "count_photos", "query": "Anna and Bob", "grain": None}), ANSWER])

    block, _ = agentic_gather(counted, FakeEmbedder(), client, "fake", OWNER, "Anna with Bob")

    assert re.search(r"\bcount: 1 photo\(s\)", block), block


def test_grounding_names_the_people_in_each_photo_once(conn):
    for photo_id in (1, 2, 3):
        _photo(conn, photo_id, f"2025-0{photo_id}-01T10:00:00")
    _person(conn, "Anna", [1, 3])
    _person(conn, "Bob", [1])
    second_anna_group = add_face_group(conn, person_id=conn.execute(
        "SELECT id FROM people WHERE name = 'Anna'").fetchone()["id"])
    add_face(conn, photo_id=3, group_id=second_anna_group, vector=FACE_VECTOR)
    add_face(conn, photo_id=2, group_id=add_face_group(conn), vector=FACE_VECTOR)

    blocks = {_photo_ids(block)[0]: block.splitlines()
              for block in build_context(conn, [1, 2, 3]).split("\n\n")}

    assert "people: Anna, Bob" in blocks[1]
    assert "people: Anna" in blocks[3]
    assert not [line for line in blocks[2] if line.startswith("people:")]


@pytest.fixture
def chat(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    fake = FakeInferenceClient(responses=[ROUTE_NONE] * 4, streams=[["ok"]] * 4)
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (fake, "fake"))
    app = create_app(settings)
    conn = app.state.context.conn
    for photo_id in (1, 2, 3, 4):
        _photo(conn, photo_id, f"2025-0{photo_id}-01T10:00:00")
    _vector(conn, 4, "dog")
    _person(conn, "Anna", [1, 2, 3])
    _person(conn, "Bob", [4])
    with TestClient(app) as client:
        yield client, fake


def _deltas(body: str) -> str:
    text = []
    for line in body.splitlines():
        if line.startswith("data:"):
            payload = json.loads(line[len("data:"):])
            text.append(payload.get("delta", "") if isinstance(payload, dict) else "")
    return "".join(text)


def _grounded_ids(fake: FakeInferenceClient) -> set[int]:
    _, messages = fake.calls[-1]
    return set(_photo_ids("\n".join(str(m["content"]) for m in messages)))


def test_router_none_for_a_person_question_grounds_on_the_persons_photos(chat):
    client, fake = chat
    set_prefs(client.app.state.context.conn, OWNER, guardrails=False, direct_answers=True)

    client.get("/chat/stream", params={"q": "where is Anna"})

    assert _grounded_ids(fake) == {1, 2, 3}


def test_guardrails_never_refuse_a_question_naming_a_person(chat):
    client, fake = chat
    set_prefs(client.app.state.context.conn, OWNER, guardrails=True, direct_answers=True)

    body = client.get("/chat/stream", params={"q": "where is anna"}).text

    assert GUARDRAIL_REFUSAL not in _deltas(body)
    assert _grounded_ids(fake) == {1, 2, 3}
