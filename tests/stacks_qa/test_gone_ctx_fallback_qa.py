"""Regression tests (TECH-64 run): every photo link whose ctx names no live collection — a
gone "similar" origin, an unknown ctx, a rebuilt memory — opens a plain library leaf that
keeps the library's filters on close and leaves the similar strip whole (design §13.1)."""

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from tests.factories import add_photo
from web.app import create_app

GONE_ORIGIN_ID = 999
FILTER = "date_from=2025-01-01"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.similar_score_min = 0.0
    app = create_app(settings)
    conn = app.state.context.conn
    for photo_id in (1, 2, 3, 4):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
                  caption="x", shot_at=f"2025-07-1{photo_id}T10:00:00")
    with TestClient(app) as test_client:
        yield test_client


def _close_href(body: str) -> str:
    marker = 'class="photo-close" href="'
    start = body.index(marker) + len(marker)
    return body[start:body.index('"', start)]


def test_a_link_from_a_gone_similar_origin_closes_to_the_filtered_library(client):
    body = client.get(f"/photo/2?ctx=similar:{GONE_ORIGIN_ID}&{FILTER}").text

    assert "In</span> <strong>Library</strong>" in body
    assert _close_href(body) == f"/library?{FILTER}"
    assert "ctx=similar" not in body


def test_an_unknown_ctx_opens_a_library_leaf_that_does_not_carry_it(client):
    body = client.get("/photo/2?ctx=bogus").text

    assert "In</span> <strong>Library</strong>" in body
    assert 'class="collection-collage"' not in body
    assert "ctx=bogus" not in body
    assert _close_href(body) == "/library"


def test_a_gone_memory_link_leaves_the_similar_strip_whole(client):
    conn = client.app.state.context.conn
    write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('subject', 'dog')")
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'subject' AND label = 'dog'"
    ).fetchone()["id"]
    for photo_id in (1, 2, 4):
        conn.execute(
            "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 1.0, 'siglip')",
            (photo_id, tag_id),
        )
    replace_memories(conn, 1, [Memory("Beach day", "desc", [1, 2], "sig")])

    body = client.get("/photo/1/similar?ctx=album:memories::memory-9").text

    assert 'href="/photo/2?ctx=similar:1"' in body
    assert 'href="/photo/4?ctx=similar:1"' in body


@pytest.mark.parametrize("kind", ["stack", "similar", "duplicates"])
def test_a_ctx_id_past_the_sqlite_integer_range_falls_back_like_an_unknown_id(client, kind):
    # An id past SQLite's 64-bit integer raised OverflowError, so the photo page answered 500.
    lenient = TestClient(client.app, raise_server_exceptions=False)

    for huge_id in ("9" * 40, str(2**63)):
        response = lenient.get(f"/photo/2?ctx={kind}:{huge_id}&{FILTER}")

        assert response.status_code == 200, (huge_id, response.status_code)
        assert "In</span> <strong>Library</strong>" in response.text, huge_id
        assert _close_href(response.text) == f"/library?{FILTER}", huge_id
        assert f"ctx={kind}" not in response.text, huge_id
