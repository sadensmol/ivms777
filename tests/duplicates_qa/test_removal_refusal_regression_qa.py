"""A refused Remove all writes nothing (TECH-73, AC6)."""

from tests.duplicates_qa.support import bits, library_photo, link, removal_requested


def test_remove_all_after_the_main_photo_was_queued_is_refused_with_no_write(client):
    conn = client.app.state.context.conn
    main = library_photo(conn, "r1", phash=bits(0), pixels=(4000, 3000))
    first = library_photo(conn, "r2", phash=bits(2), pixels=(3000, 2000))
    second = library_photo(conn, "r3", phash=bits(4), pixels=(2000, 1500))
    link(conn, first, main)
    link(conn, second, main)

    queued_main = client.post(f"/photo/{main}/duplicates/{main}/remove")
    remove_all = client.post(f"/photo/{main}/duplicates/remove-all")

    assert queued_main.status_code == 200
    assert remove_all.status_code == 409
    assert not removal_requested(conn, first)
    assert not removal_requested(conn, second)
