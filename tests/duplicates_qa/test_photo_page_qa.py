"""AC5, AC6: the Duplicates section of the photo page and its Remove endpoints (TECH-73)."""

import re

from tests.duplicates_qa.support import (
    OTHER_OWNER,
    bits,
    library_photo,
    link,
    removal_requested,
)

ZERO = bits(0)


def _group(conn, tag: str = "c", *, owner_id: int = 1) -> tuple[int, int, int]:
    main = library_photo(conn, f"{tag}1", owner_id=owner_id, phash=ZERO, pixels=(4000, 3000))
    near = library_photo(conn, f"{tag}2", owner_id=owner_id, phash=bits(8), pixels=(3000, 2000))
    same = library_photo(conn, f"{tag}3", owner_id=owner_id, phash=ZERO, pixels=(2000, 1500))
    link(conn, near, main)
    link(conn, same, main)
    return main, near, same


def _photo_exists(conn, photo_id: int) -> bool:
    return conn.execute("SELECT 1 FROM photos WHERE id = ?", (photo_id,)).fetchone() is not None


def test_a_member_page_lists_the_group_with_likeness_and_remove_buttons(client):
    main, near, same = _group(client.app.state.context.conn)

    body = client.get(f"/photo/{near}").text

    for other in (main, same):
        assert re.search(rf"/photo/{other}\?ctx=duplicates(?::|%3A){near}(?![0-9])", body), other
        assert f"/photo/{near}/duplicates/{other}/remove" in body
    assert f"/photo/{near}/duplicates/remove-all" in body
    assert re.search(r"\b8[78](?:[.,]5)?\s*%", body)


def test_a_duplicates_leaf_closes_to_its_origin_photo_and_pages_within_the_group(client):
    _, near, same = _group(client.app.state.context.conn)

    body = client.get(f"/photo/{same}?ctx=duplicates:{near}").text

    assert f'class="photo-close" href="/photo/{near}?ctx=library"' in body
    assert "var ivmsCloseReplaces = true" in body
    assert re.search(
        rf'class="photo-nav prev" href="/photo/{near}\?ctx=duplicates(?::|%3A){near}"', body
    )


def test_remove_records_a_request_and_shows_removing(client):
    conn = client.app.state.context.conn
    main, near, _ = _group(conn)

    response = client.post(f"/photo/{main}/duplicates/{near}/remove")

    assert response.status_code == 200
    assert "Removing" in response.text
    assert removal_requested(conn, near)
    assert _photo_exists(conn, near)


def test_remove_all_requests_every_member_and_keeps_the_main_photo(client):
    conn = client.app.state.context.conn
    main, near, same = _group(conn)

    response = client.post(f"/photo/{main}/duplicates/remove-all")

    assert response.status_code == 200
    assert removal_requested(conn, near)
    assert removal_requested(conn, same)
    assert not removal_requested(conn, main)


def test_remove_is_refused_for_a_photo_in_no_group(client):
    conn = client.app.state.context.conn
    alone = library_photo(conn, "d1", phash=ZERO)

    response = client.post(f"/photo/{alone}/duplicates/{alone}/remove")

    assert response.status_code == 409
    assert response.text.strip()
    assert not removal_requested(conn, alone)
    assert _photo_exists(conn, alone)


def test_remove_is_refused_for_a_photo_of_another_owner(client):
    conn = client.app.state.context.conn
    main, near, _ = _group(conn)
    their_main, their_near, _ = _group(conn, "e", owner_id=OTHER_OWNER)

    own = client.post(f"/photo/{main}/duplicates/{near}/remove")
    theirs = client.post(f"/photo/{their_main}/duplicates/{their_near}/remove")

    assert own.status_code == 200
    assert 400 <= theirs.status_code < 500
    assert not removal_requested(conn, their_near)


def test_remove_is_refused_when_no_photo_of_the_group_would_stay(client):
    conn = client.app.state.context.conn
    main = library_photo(conn, "f1", phash=ZERO, pixels=(4000, 3000))
    member = library_photo(conn, "f2", phash=ZERO, pixels=(3000, 2000))
    link(conn, member, main)

    first = client.post(f"/photo/{member}/duplicates/{main}/remove")
    last = client.post(f"/photo/{member}/duplicates/{member}/remove")

    assert first.status_code == 200
    assert removal_requested(conn, main)
    assert last.status_code == 409
    assert last.text.strip()
    assert not removal_requested(conn, member)
