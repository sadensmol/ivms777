"""TECH-68 AC2 — a Prepare or ↻ Regenerate post without the `idea` field keeps the stored
idea, and the film it starts still reads it (design §11.1). The idea is first stored
through the form, so the post that keeps it is the one under test."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from feed.store import read_presentation
from tests.factories import add_photo
from tests.test_web_feed import FakeModels
from tests.test_web_feed_idea_qa import conn_of, group_of, prepare, stored
from web.app import create_app

IDEA = "grandma's 80th birthday, make it funny, jazz piano"


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    replace_memories(conn, settings.owner_id,
                     [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("data", [{"lang": "en"}, {"lang": "en", "narrator": ""}],
                         ids=["no-field", "narrator-only"])
def test_a_post_without_the_idea_field_keeps_the_stored_idea(client, data):
    prepare(client, {"lang": "en", "idea": IDEA})
    assert stored(client) == IDEA
    response = prepare(client, data)
    assert response.status_code == 303
    assert stored(client) == IDEA
    film = read_presentation(conn_of(client), group_of(client), "en")
    assert film is not None and film.status == "ready"
    assert film.decisions["story"].get("idea") == IDEA
