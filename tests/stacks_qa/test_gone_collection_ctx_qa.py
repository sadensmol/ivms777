"""Regression tests (TECH-64 run): a photo link whose memory no longer exists (a memories
rebuild renamed it) opens the photo as a plain library leaf, like a gone stack does: no
collage of the whole library and no dead ctx carried on its links (design §13, §13.1)."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from tests.factories import add_photo
from web.app import create_app

GONE_ALBUM_CTX = "album:memories::memory-9"
GONE_CHAT_MEMORY_CTX = "chat-memory:memory-9"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    for photo_id in (1, 2, 3, 4):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
                  caption="x", shot_at=f"2025-07-1{photo_id}T10:00:00")
    replace_memories(conn, 1, [Memory("Beach day", "An afternoon by the water.", [1, 2], "sig")])
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("gone_ctx", [GONE_ALBUM_CTX, GONE_CHAT_MEMORY_CTX])
def test_a_gone_memory_link_opens_the_photo_as_a_library_leaf_without_a_collage(client, gone_ctx):
    body = client.get("/photo/2", params={"ctx": gone_ctx}).text

    assert "In</span> <strong>Library</strong>" in body
    assert 'class="collection-collage"' not in body


@pytest.mark.parametrize("gone_ctx", [GONE_ALBUM_CTX, GONE_CHAT_MEMORY_CTX])
def test_a_gone_memory_link_does_not_carry_its_dead_ctx_on_the_photo_links(client, gone_ctx):
    body = client.get("/photo/2", params={"ctx": gone_ctx}).text
    encoded = gone_ctx.replace(":", "%3A")

    assert f"ctx={encoded}" not in body
    assert f"ctx={gone_ctx}" not in body
