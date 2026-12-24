import pytest
from fastapi.testclient import TestClient

from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from tests.factories import add_photo
from tests.pages import Page, thumb_ids
from web.app import create_app


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    fake = FakeEmbedder()
    for pid, word in ((1, "beach"), (2, "keyboard")):
        add_photo(app.state.context.conn, photo_id=pid, content_hash=word, thumb_key=f"{word}.jpg")
        write_vector(app.state.context.conn, pid, fake.embed_texts([word])[0])
    with TestClient(app) as test_client:
        yield test_client


def test_search_box_is_on_the_library_page(client):
    assert Page(client.get("/library").text).find_all("input", name="q")


def test_search_returns_the_matching_photo_first(client):
    shown = thumb_ids(client.get("/library?q=beach").text)
    assert shown[0] == 1


def test_keyword_match_surfaces_via_fusion(client):
    # A caption-only match (no close vector) still appears, proving keyword feeds fusion.
    conn = client.app.state.context.conn
    pid = add_photo(conn, content_hash="zz" * 32, thumb_key="zz.jpg", caption="Zermatt ski trip")
    write_vector(conn, pid, FakeEmbedder().embed_texts(["unrelated subject"])[0])
    conn.execute(
        "INSERT INTO photo_fts(rowid, caption, tags_text) VALUES (?, 'Zermatt ski trip', '')", (pid,)
    )
    assert pid in thumb_ids(client.get("/library?q=Zermatt").text)


def test_duplicates_toggle_is_offered(client):
    page = Page(client.get("/library").text)
    toggles = [e for e in page.elements
               if "dupes=1" in e.attrs.get("href", "") or e.attrs.get("name") == "dupes"]
    assert toggles


def test_duplicates_filter_shows_only_multi_source_photos(client):
    conn = client.app.state.context.conn
    dup = add_photo(conn, content_hash="dd" * 32, thumb_key="dd.jpg",
                    sources=("Pictures/a.jpg", "Backup/a.jpg"))
    shown = thumb_ids(client.get("/library?dupes=1").text)
    assert dup in shown
    assert 1 not in shown  # the beach photo has a single source


def test_facet_filter_narrows_search_results(client):
    # Candidate generation now goes through search/retriever.py's candidates(), but
    # the hard EXIF-facet narrowing (_filter_where) must still apply exactly: a
    # facet-mismatched photo is removed even though it matched the text query.
    conn = client.app.state.context.conn
    matching = add_photo(conn, content_hash="cc" * 32, thumb_key="cc.jpg")
    write_vector(conn, matching, FakeEmbedder().embed_texts(["beach"])[0])
    conn.execute(
        "INSERT INTO photo_facets(photo_id, key, value_text) VALUES (?, 'camera_model', 'X-T5')",
        (matching,),
    )
    # planned=1 skips the planner redirect (§9.1), which would otherwise rebuild
    # the param set from a planner spec and drop the explicit f_camera_model.
    shown = thumb_ids(client.get("/library?q=beach&f_camera_model=X-T5&planned=1").text)
    assert matching in shown
    assert 1 not in shown  # photo 1 also matches "beach" but has no camera_model
