"""AC4: the library shows main photos only, with a badge for the hidden ones (TECH-73)."""

import re

from tests.duplicates_qa.support import library_photo, link

TILE = re.compile(r'<a class="tile" href="/photo/(\d+)\?ctx=library[^"]*">(.*?)</a>', re.DOTALL)


def _tiles(body: str) -> dict[int, str]:
    return {int(photo_id): " ".join(re.sub(r"<[^>]+>", " ", inner).split())
            for photo_id, inner in TILE.findall(body)}


def _group_of_three(conn, **columns) -> tuple[int, int, int, int]:
    main = library_photo(conn, "a1", shot_at="2030-03-01T10:00:00", **columns)
    first = library_photo(conn, "a2", shot_at="2030-03-01T10:00:01", **columns)
    second = library_photo(conn, "a3", shot_at="2030-03-01T10:00:02", **columns)
    alone = library_photo(conn, "a4", shot_at="2030-02-01T10:00:00", **columns)
    link(conn, first, main)
    link(conn, second, main)
    return main, first, second, alone


def test_the_grid_shows_the_main_photo_with_a_badge_and_hides_its_members(client):
    main, _, _, alone = _group_of_three(client.app.state.context.conn)

    tiles = _tiles(client.get("/library").text)

    assert set(tiles) == {main, alone}
    assert re.search(r"⧉\s*2\b", tiles[main]), tiles[main]
    assert "⧉" not in tiles[alone]


def test_a_search_hides_the_members_of_a_group(client):
    conn = client.app.state.context.conn
    main, first, second, alone = _group_of_three(conn, caption="beach")
    for photo_id in (main, first, second, alone):
        conn.execute(
            "INSERT INTO photo_fts(rowid, caption, tags_text) VALUES (?, 'beach', '')",
            (photo_id,),
        )

    tiles = _tiles(client.get("/library/page?offset=0&q=beach&planned=1").text)

    assert set(tiles) == {main, alone}


def test_prev_and_next_from_the_library_step_over_the_members(client):
    conn = client.app.state.context.conn
    older = library_photo(conn, "b1", shot_at="2031-01-01T00:00:00")
    member = library_photo(conn, "b2", shot_at="2031-06-01T00:00:00")
    main = library_photo(conn, "b3", shot_at="2031-12-01T00:00:00")
    link(conn, member, main)

    older_page = client.get(f"/photo/{older}?ctx=library").text
    main_page = client.get(f"/photo/{main}?ctx=library").text

    assert f'class="photo-nav prev" href="/photo/{main}?' in older_page
    assert f'class="photo-nav next" href="/photo/{older}?' in main_page
