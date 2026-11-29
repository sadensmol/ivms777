"""AC9: with Russian chosen, the library shows dimension names and tag labels in
Russian, while filter values in forms, links and URLs stay English."""

import re

from tests.factories import add_photo
from tests.i18n_qa.support import has_cyrillic, store_language, visible_text

BEACH_FILTER = "/library?t_setting=beach"


def _tag(conn, photo_id: int, dimension: str, label: str) -> None:
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = ? AND label = ?", (dimension, label)
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'siglip')",
        (photo_id, tag_id),
    )


def _beach_and_forest(client) -> None:
    conn = client.app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg")
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg")
    _tag(conn, 1, "setting", "beach")
    _tag(conn, 2, "setting", "forest")


def _sidebar(body: str) -> str:
    return body[body.index('<aside class="sidebar">'):body.index("</aside>")]


def _tag_row(body: str, dimension: str, label: str) -> str:
    rows = [row for row in re.findall(r"<label\b[^>]*>.*?</label>", _sidebar(body), re.DOTALL)
            if f'name="t_{dimension}"' in row and f'value="{label}"' in row]
    assert len(rows) == 1, f"one sidebar row for {dimension}={label}"
    return rows[0]


def _chips(body: str) -> str:
    start = body.find('<div class="chips">')
    assert start != -1, "the page has no filter chips"
    return body[start:body.index("</div>", start)]


def test_the_sidebar_shows_russian_tag_labels_with_english_values(client):
    _beach_and_forest(client)
    store_language(client, "ru")

    body = client.get("/library").text
    row_text = visible_text(_tag_row(body, "setting", "beach"))

    assert has_cyrillic(row_text), row_text
    assert re.search(r"\bbeach\b", row_text) is None, row_text
    assert '<div class="facet-key">setting</div>' not in _sidebar(body)


def test_an_english_filter_url_gives_the_same_photos_with_russian_chips(client):
    _beach_and_forest(client)
    english = client.get(BEACH_FILTER).text
    store_language(client, "ru")

    russian = client.get(BEACH_FILTER).text

    assert russian.count('class="tile"') == english.count('class="tile"') == 1
    chips = _chips(russian)
    assert has_cyrillic(visible_text(chips)), chips
    assert "setting: beach" not in chips
    assert re.findall(r'href="([^"]*)"', chips) == re.findall(r'href="([^"]*)"', _chips(english))
