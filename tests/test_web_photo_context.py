import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from chat.history import add_message, current_session
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from tests.factories import add_photo
from tests.pages import Page, visible_text
from web.app import create_app

MEMORY_CTX = "?ctx=album%3Amemories%3A%3Amemory-0"
CHAT_MEMORY_CTX = "?ctx=chat-memory%3Amemory-0"


def _nav(body: str, title: str) -> str | None:
    found = Page(body).titled_links(title)
    return found[0] if found else None


def _back(body: str) -> str | None:
    return _nav(body, "Back")


def _previous(body: str) -> str | None:
    return _nav(body, "Previous (←)")


def _next(body: str) -> str | None:
    return _nav(body, "Next (→)")


def test_chat_history_citations_carry_the_chat_ctx(settings):
    # A cited thumbnail must open the photo as a leaf of the CHAT grid (§13.1),
    # so close returns to the conversation — not the library.
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg", caption="a dog")
    add_message(conn, current_session(conn, 1), "find a dog", "here [photo:2]", [2])
    with TestClient(app) as tc:
        body = tc.get("/chat").text
    assert "/photo/2?ctx=chat" in Page(body).links()


def test_cited_photo_from_chat_closes_back_to_the_conversation(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg", caption="a dog")
    add_message(conn, current_session(conn, 1), "find a dog", "here [photo:2]", [2])
    with TestClient(app) as tc:
        body = tc.get("/photo/2?ctx=chat").text
    assert _back(body) == "/chat"
    assert "In Chat" in visible_text(body)


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-1{pid}T10:00:00")
    replace_memories(conn, 1, [
        Memory("Beach day", "An afternoon by the water.", [1, 2, 3], "sig"),
    ])
    with TestClient(app) as test_client:
        yield test_client


def test_photo_in_a_memory_shows_the_memory_first_and_pages_within_it(client):
    body = client.get("/photo/2?ctx=album:memories::memory-0").text
    text = visible_text(body)
    assert "Beach day" in text
    assert "An afternoon by the water." in text
    assert "2 / 3" in text
    assert _previous(body) == f"/photo/1{MEMORY_CTX}"
    assert _next(body) == f"/photo/3{MEMORY_CTX}"
    assert _back(body) == "/organize?by=memories"


def test_last_photo_in_a_memory_has_no_next_into_the_library(client):
    body = client.get("/photo/3?ctx=album:memories::memory-0").text
    assert _next(body) is None
    assert _previous(body) == f"/photo/2{MEMORY_CTX}"


def test_photo_in_a_memory_shows_a_collage_of_all_its_members(client):
    body = client.get("/photo/2?ctx=album:memories::memory-0").text
    page = Page(body)
    assert page.collage_ids() == [1, 2, 3]
    assert all(f"/thumb/{pid}" in page.images() for pid in (1, 2, 3))
    assert all(f"/photo/{pid}{MEMORY_CTX}" in page.links() for pid in (1, 2, 3))


def test_memory_shown_in_chat_pages_within_it_but_closes_to_chat(client):
    # A memory opened from chat is the SAME grid as in Organize — it pages within
    # the memory's photos and shows the whole-memory collage — but "close" returns
    # UP to the conversation, not to /organize (§10, §13.1).
    body = client.get("/photo/2?ctx=chat-memory:memory-0").text
    assert "Beach day" in visible_text(body)
    assert "2 / 3" in visible_text(body)
    assert _previous(body) == f"/photo/1{CHAT_MEMORY_CTX}"
    assert _next(body) == f"/photo/3{CHAT_MEMORY_CTX}"
    assert _back(body) == "/chat"
    assert Page(body).collage_ids() == [1, 2, 3]


def test_memory_shown_in_chat_excludes_members_from_similar(settings):
    # Same member-exclusion as the Organize memory leaf: a photo already in the
    # collage is not repeated in the "similar" strip (§13).
    from embedding.fakes import FakeEmbedder
    from embedding.store import write_vector
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # This 4-photo fixture is about member EXCLUSION, not ranking: a tag carried by
    # 3 of 4 photos has almost no idf, so every score sits under the real
    # `similar_score_min`. Drop the floor so the exclusion is what is measured.
    settings.similar_score_min = 0.0
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg", caption="x")
    write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('subject', 'dog')")
    tid = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'subject' AND label = 'dog'"
    ).fetchone()["id"]
    for pid in (1, 2, 4):
        conn.execute(
            "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 1.0, 'siglip')",
            (pid, tid),
        )
    replace_memories(conn, 1, [Memory("Beach day", "desc", [1, 2, 3], "sig")])
    with TestClient(app) as tc:
        body = tc.get("/photo/1/similar?ctx=chat-memory:memory-0").text
    assert "/photo/4?ctx=similar:1" in Page(body).links()
    assert "/photo/2?ctx=similar:1" not in Page(body).links()


def test_stale_chat_memory_ctx_falls_back_to_the_library(client):
    # If the memory no longer exists (rebuilt away), the leaf degrades to the
    # library rather than 500ing (§13.1 fallback).
    body = client.get("/photo/2?ctx=chat-memory:memory-99").text
    assert "In Library" in visible_text(body)


def test_library_photo_has_no_member_collage(client):
    # The library/search collection is unbounded, so no whole-collection collage.
    body = client.get("/photo/2?ctx=library").text
    assert Page(body).collage_ids() == []


def test_similar_strip_excludes_photos_already_in_the_memory(settings):
    # A photo that is both "similar" and a memory member must not repeat in the
    # similar strip — the collage already shows it (§13).
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.similar_score_min = 0.0  # see above: exclusion fixture, not a ranking one
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg", caption="x")
    write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])  # origin needs a vector
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('subject', 'dog')")
    tid = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'subject' AND label = 'dog'"
    ).fetchone()["id"]
    for pid in (1, 2, 4):  # 2 is a member, 4 is not — both share the subject 'dog'
        conn.execute(
            "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 1.0, 'siglip')",
            (pid, tid),
        )
    replace_memories(conn, 1, [Memory("Beach day", "desc", [1, 2, 3], "sig")])
    with TestClient(app) as tc:
        # The strip loads via the async fragment route now, carrying ctx forward
        # so the member-exclusion matches the main /photo route exactly.
        body = tc.get("/photo/1/similar?ctx=album:memories::memory-0").text
    assert "/photo/4?ctx=similar:1" in Page(body).links()
    assert "/photo/2?ctx=similar:1" not in Page(body).links()


def test_static_assets_are_cache_busted(client):
    # app.css / chat.js carry a ?v=<mtime> so a browser never serves a stale copy
    # after a rebuild (this is why CSS/JS changes "didn't show" before).
    body = client.get("/photo/1?ctx=library").text
    sheets = [e.attrs["href"] for e in Page(body).find_all("link", rel="stylesheet")]
    assert any(href.startswith("/static/app.css?v=") for href in sheets), sheets


def test_photo_in_the_library_pages_across_the_library(client):
    body = client.get("/photo/2?ctx=library").text
    assert "In Library" in visible_text(body)
    assert _previous(body) == "/photo/3?ctx=library"
    assert _next(body) == "/photo/1?ctx=library"
