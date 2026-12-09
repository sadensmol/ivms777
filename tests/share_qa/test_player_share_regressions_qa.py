"""TECH-84 regression: paths of the player and the copied address that the criteria tests
do not reach — a locked photo leaf, a link with an expiry date, the stored token kept off
the internet pages, and the app's own address when no player is reachable."""

import re
from datetime import UTC, datetime, timedelta

import jwt

from albums.share_links import LinkOptions, create_memory_link
from tests.share_qa.support import (
    CLOSED_METRICS,
    LOGIN,
    OWNER,
    PASSWORD,
    TITLE,
    LazyClient,
    jwt_for,
    open_link,
    share_rows,
    share_settings,
)
from web.app import create_app


def test_a_locked_links_photo_leaf_shows_the_login_form_and_no_photo(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    leaf = player.get(f"/s/{token}/photo/1")

    assert leaf.status_code == 200
    assert 'name="password"' in leaf.text
    assert f"/s/{token}/img/1" not in leaf.text
    assert TITLE not in leaf.text


def test_a_link_with_an_expiry_date_opens_on_the_player_and_its_jwt_ends_then(
    settings, conn, library, player,
):
    last_day = datetime.now(tz=UTC).date() + timedelta(days=3)
    link = create_memory_link(conn, OWNER, library.film,
                              LinkOptions(expires_on=last_day, show_names=True),
                              datetime.now(tz=UTC))
    token = jwt_for(settings, link)

    claims = jwt.decode(token, options={"verify_signature": False})
    expires = datetime.fromtimestamp(claims["exp"], tz=UTC)
    assert expires.date() == last_day + timedelta(days=1)
    assert player.get(f"/s/{token}").status_code == 200


def test_the_player_pages_never_show_the_links_stored_token(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    for path in (f"/s/{token}", f"/s/{token}/photo/1"):
        page = player.get(path)
        assert page.status_code == 200, path
        assert link.token not in page.text, path


def test_with_no_reachable_player_share_copies_the_apps_own_stored_token_address(
    settings, conn, library, fake_models,
):
    unreachable = share_settings(settings.data_dir, player_public_url=None,
                                 tunnel_metrics_url=CLOSED_METRICS)
    client = LazyClient(lambda: create_app(unreachable))
    try:
        answer = client.post("/shares", data={"by": "memories", "key": "memory-0",
                                              "show_names": "1"})
    finally:
        client.close()

    assert answer.status_code == 200
    assert share_rows(conn) == 1
    stored = conn.execute("SELECT token FROM share_links").fetchone()["token"]
    assert re.search(rf"http://testserver/s/{re.escape(stored)}(?![\w-])", answer.text)
    assert "/s/eyJ" not in answer.text

