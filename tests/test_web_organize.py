import pytest
from fastapi.testclient import TestClient

from tests.factories import add_photo
from tests.pages import Page, main, visible_text
from web.app import create_app


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg",
              shot_at="2025-07-12T09:00:00", camera="X-T5")
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg",
              shot_at="2025-07-12T09:10:00", camera="X-T5")
    with TestClient(app) as test_client:
        yield test_client


def _selected(body: str, name: str) -> list[str]:
    [select] = Page(body).find_all("select", name=name)
    return [e.attrs.get("value", "") for e in select.descendants
            if e.tag == "option" and "selected" in e.attrs]


def _nav(body: str):
    [nav] = Page(body).find_all("nav")
    return nav


def test_organize_tab_is_in_the_nav(client):
    assert "/organize" in Page(client.get("/library").text).links()


def test_organize_offers_the_live_types_in_the_dropdown(client):
    text = visible_text(client.get("/organize").text)
    for label in ("By date", "By camera", "By place"):
        assert label in text
    assert "By similarity" not in text


def test_date_shows_a_grain_selector(client):
    assert Page(client.get("/organize?by=date").text).controls("grain")


def test_organize_returns_to_the_last_opened_organizer(client):
    client.get("/organize?by=camera")
    assert _selected(client.get("/organize").text, "by") == ["camera"]


def test_organize_remembers_the_date_grain(client):
    client.get("/organize?by=date&grain=year")
    assert _selected(client.get("/organize").text, "grain") == ["year"]


def test_date_grain_year_titles_albums_by_year(client):
    body = client.get("/organize?by=date&grain=year").text
    assert "2025" in [e.text for e in Page(body).find_all("h2")]


def test_default_organization_is_by_date_month_with_a_described_album(client):
    text = visible_text(client.get("/organize").text)
    assert "July 2025" in text
    assert "2 photos" in text


def test_choosing_an_organization_type_shows_its_albums(client):
    text = visible_text(client.get("/organize?by=camera").text)
    assert "X-T5" in text
    assert "taken with X-T5" in text


def test_unknown_type_falls_back_to_default(client):
    assert client.get("/organize?by=nonsense").status_code == 200


def test_organize_no_longer_links_to_voices(client):
    targets = Page(main(client.get("/organize").text)).targets()
    assert not {"/voices", "/organize/voices"} & targets


def test_the_nav_lists_seven_destinations_in_order(client):
    nav = _nav(client.get("/library").text)
    assert [e.attrs.get("href") for e in nav.descendants if e.tag == "a"] == [
        "/upload", "/library", "/map", "/chat", "/organize", "/people", "/voices",
        "/admin/video"]
    labels = [e.attrs.get("aria-label") for e in nav.descendants if e.tag == "button"]
    assert "Settings" in labels
