"""TECH-84 AC1, AC5, AC6, AC7, AC9: a link made on an Organize card (**Share…**) is copied
with the player's address and opens there with no ivms777 session; `/shares` lists and
revokes it."""

import re

import pytest
from fastapi.testclient import TestClient

from tests.share_qa.support import (
    AUDIO,
    EN_TIMELINE,
    LOGIN,
    PASSWORD,
    QUICK_HOST,
    RU_TIMELINE,
    TITLE,
    LazyClient,
    assert_link_dead,
    detail_bytes,
    link_tokens,
    open_link,
    share_rows,
    share_settings,
)
from web.app import create_app

PROTECTED = "with a login and password"


def _share(client: TestClient | LazyClient, key: str = "memory-0", **form: str):
    """Create a link the way the card's **Share…** form does."""
    data = {"by": "memories", "key": key, "grain": "", "expires_on": "", "show_names": "1",
            "login": "", "password": ""}
    data.update(form)
    return client.post("/shares", data=data)


def _only_token(text: str, base: str | None = None) -> str:
    tokens = link_tokens(text) if base is None else link_tokens(text, base)
    assert len(tokens) == 1, f"expected one player link, found {tokens}"
    return tokens[0]


def _plays(player: TestClient, token: str, language: str, timeline: dict) -> None:
    answer = player.get(f"/s/{token}/timeline.json?lang={language}")
    assert answer.status_code == 200
    assert answer.json() == timeline


def _link_id(conn) -> int:
    row = conn.execute("SELECT id FROM share_links ORDER BY id DESC LIMIT 1").fetchone()
    assert row is not None, "no link was made"
    return int(row["id"])


# --- AC1: made on the card, opened on the player -------------------------------------


def test_a_link_made_on_a_memory_card_opens_through_the_player_with_no_session(
    app_client, player,
):
    made = _share(app_client)
    assert made.status_code == 200
    token = _only_token(made.text)

    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert TITLE in page.text
    assert f"/s/{token}/img/1" in page.text
    image = player.get(f"/s/{token}/img/1?size=detail")
    assert image.status_code == 200
    assert image.content == detail_bytes(1)
    _plays(player, token, "en", EN_TIMELINE)
    narration = player.get(f"/s/{token}/audio/narration?lang=en")
    assert narration.content == AUDIO[("film", "en", "narration")]


def test_a_player_link_plays_the_memorys_russian_film(app_client, player):
    token = _only_token(_share(app_client).text)

    _plays(player, token, "ru", RU_TIMELINE)
    assert (player.get(f"/s/{token}/audio/music?lang=ru").content
            == AUDIO[("film", "ru", "music")])


# --- AC5 at Share…: the fields and the refusals --------------------------------------


def test_the_share_form_of_a_memory_card_offers_a_login_and_a_password(app_client):
    page = app_client.get("/organize?by=memories").text

    forms = re.findall(r'<form\b[^>]*"/shares"[^>]*>.*?</form>', page, re.DOTALL)
    assert forms, "the page has no Share form"
    assert all('name="login"' in form and 'name="password"' in form for form in forms)


@pytest.mark.parametrize(("login", "password", "reason"), [
    pytest.param(LOGIN, "", "password", id="a-login-without-a-password"),
    pytest.param("", PASSWORD, "login", id="a-password-without-a-login"),
    pytest.param(LOGIN, "seven-c", "password", id="a-short-password"),
    pytest.param("a b", PASSWORD, "login", id="a-bad-login"),
])
def test_a_bad_pair_on_share_is_refused_with_400_and_its_reason_and_makes_no_link(
    app_client, conn, login, password, reason,
):
    answer = _share(app_client, login=login, password=password)

    assert answer.status_code == 400
    assert reason in answer.text.lower()
    assert share_rows(conn) == 0


# --- AC6, AC7, AC9: /shares lists, marks and revokes ---------------------------------


def test_shares_copies_player_addresses_and_marks_the_link_with_a_password(
    app_client, player,
):
    _share(app_client)
    _share(app_client, login=LOGIN, password=PASSWORD)

    listed = app_client.get("/shares").text

    tokens = link_tokens(listed)
    assert len(tokens) == 2
    assert listed.count(PROTECTED) == 1
    for token in tokens:
        assert player.get(f"/s/{token}").status_code == 200


def test_revoke_on_shares_stops_the_link_on_the_player_at_once(app_client, conn, player):
    token = _only_token(_share(app_client).text)

    revoked = app_client.post(f"/shares/{_link_id(conn)}/revoke")

    assert revoked.status_code == 200
    assert link_tokens(app_client.get("/shares").text) == []
    assert_link_dead(player, token)


def test_another_account_cannot_list_or_revoke_a_link(
    settings, conn, library, other_app_client, player,
):
    link, token = open_link(conn, settings, library.film)

    listed = other_app_client.get("/shares").text
    revoked = other_app_client.post(f"/shares/{link.id}/revoke")

    assert token not in listed and link.token not in listed
    assert revoked.status_code == 404
    assert share_rows(conn) == 1
    _plays(player, token, "en", EN_TIMELINE)


def test_without_a_configured_address_the_link_uses_the_quick_tunnel_host(
    settings, library, fake_models, quick_tunnel, player,
):
    quick = share_settings(settings.data_dir, player_public_url=None,
                           tunnel_metrics_url=quick_tunnel)
    client = LazyClient(lambda: create_app(quick))
    try:
        answer = _share(client)
    finally:
        client.close()

    token = _only_token(answer.text, base=f"https://{QUICK_HOST}")
    _plays(player, token, "en", EN_TIMELINE)
