"""TECH-63 QA regressions: chat by person with direct answers off (AC9, AC12)."""

import json
import re

from fastapi.testclient import TestClient

from chat.agent import agentic_gather
from chat.prefs import set_prefs
from config import Settings
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from inference.fakes import FakeInferenceClient
from tests.factories import add_face, add_face_group, add_person, add_photo
from web.app import create_app

OWNER = 1
FACE_VECTOR = (1.0, 0.0, 0.0, 0.0)
NO_MATCH = "No photos matched."
ROUTE_NONE = json.dumps({"tool": "none", "query": None})
ANSWER = json.dumps({"action": "answer", "query": None, "grain": None})


def _photo(conn, photo_id: int) -> None:
    add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
              shot_at=f"2025-0{photo_id}-01T10:00:00")


def _person(conn, name: str, photo_ids: list[int]) -> None:
    group_id = add_face_group(conn, person_id=add_person(conn, name=name))
    for photo_id in photo_ids:
        add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)


def test_agentic_search_for_a_person_with_no_photo_grounds_on_no_photos_matched(conn):
    _photo(conn, 1)
    write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])
    _person(conn, "Carl", [])
    client = FakeInferenceClient(responses=[
        json.dumps({"action": "search", "query": "Carl", "grain": None}), ANSWER])

    block, grounded = agentic_gather(
        conn, FakeEmbedder(), client, "fake", OWNER, "show me Carl")

    assert grounded
    assert NO_MATCH in block
    assert "[photo:" not in block


def test_primed_search_for_a_person_with_no_photo_grounds_on_no_photos_matched(conn):
    _photo(conn, 1)
    write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])
    _person(conn, "Carl", [])
    client = FakeInferenceClient(responses=[ANSWER])

    block, grounded = agentic_gather(
        conn, FakeEmbedder(), client, "fake", OWNER, "show me photos of Carl",
        prime=True, prime_as_evidence=True)

    assert grounded
    assert NO_MATCH in block
    assert "[photo:" not in block


class UnreachableEmbedder(FakeEmbedder):
    """The image model is down: every text embedding fails, as the models client does."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("models service unreachable")


def test_failed_image_search_for_a_person_grounds_on_their_photos_not_on_no_match(conn):
    for photo_id in (1, 2, 3):
        _photo(conn, photo_id)
    _person(conn, "Anna", [1, 2])
    client = FakeInferenceClient(responses=[ANSWER])

    block, grounded = agentic_gather(
        conn, UnreachableEmbedder(), client, "fake", OWNER, "where is Anna",
        prime=True, prime_as_evidence=True)

    assert grounded
    assert NO_MATCH not in block
    assert {int(pid) for pid in re.findall(r"\[photo:(\d+)\]", block)} == {1, 2}


def test_router_none_with_guardrails_on_and_direct_answers_off_grounds_on_the_person(
    settings, monkeypatch,
):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    fake = FakeInferenceClient(responses=[ROUTE_NONE, ANSWER, ANSWER], streams=[["ok"]])
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (fake, "fake"))
    app = create_app(settings)
    conn = app.state.context.conn
    for photo_id in (1, 2, 3):
        _photo(conn, photo_id)
    write_vector(conn, 3, FakeEmbedder().embed_texts(["dog"])[0])
    _person(conn, "Anna", [1, 2])
    _person(conn, "Bob", [3])
    set_prefs(conn, OWNER, guardrails=True, direct_answers=False)

    with TestClient(app) as client:
        client.get("/chat/stream", params={"q": "where is Anna"})

    _, messages = fake.calls[-1]
    prompt = "\n".join(str(message["content"]) for message in messages
                       if message["role"] == "user")
    assert {int(pid) for pid in re.findall(r"\[photo:(\d+)\]", prompt)} == {1, 2}
