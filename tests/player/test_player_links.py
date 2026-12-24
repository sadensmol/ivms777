"""Making a share link for the player (design §3.2, §11.4): the Organize card's **Share…**
form, the store's login and password rules, the address `/shares` copies (the configured
player, the quick tunnel or the app itself), and listing and revoking a link."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from albums.share_links import create_memory_link
from tests.pages import forms, visible_text
from tests.player.support import (
    AUDIO,
    CLOSED_METRICS,
    EN_TIMELINE,
    LOGIN,
    OWNER,
    PASSWORD,
    PUBLIC_URL,
    QUICK_HOST,
    RU_TIMELINE,
    TITLE,
    LazyClient,
    assert_link_dead,
    detail_bytes,
    link_options,
    link_tokens,
    merged,
    open_link,
    references,
    share_rows,
    share_settings,
)
from web.app import create_app

PROTECTED = "with a login and password"
GOOD_PASSWORD = "eight-ch"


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




def test_a_link_made_on_a_memory_card_opens_through_the_player_with_no_session(
    app_client, player,
):
    made = _share(app_client)
    assert made.status_code == 200
    token = _only_token(made.text)

    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert TITLE in visible_text(page.text)
    assert f"/s/{token}/img/1" in references(page.text)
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




def test_the_share_form_of_a_memory_card_offers_a_login_and_a_password(app_client):
    page = app_client.get("/organize?by=memories").text

    share_forms = [form for form in forms(page) if form.action == "/shares"]
    assert share_forms, "the page has no Share form"
    assert all({"login", "password"} <= form.fields for form in share_forms)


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
    assert reason in visible_text(answer.text).lower()
    assert share_rows(conn) == 0




def test_shares_copies_player_addresses_and_marks_the_link_with_a_password(
    app_client, player,
):
    _share(app_client)
    _share(app_client, login=LOGIN, password=PASSWORD)

    listed = app_client.get("/shares").text

    tokens = link_tokens(listed)
    assert len(tokens) == 2
    assert visible_text(listed).count(PROTECTED) == 1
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
    assert link_tokens(answer.text, base="http://testserver") == [stored]
    assert link_tokens(answer.text) == []


def _refusal(conn, group_id: int, login: str | None, password: str | None) -> str | None:
    """The reason the store gives for a link with this pair, or None when it made one."""
    refused = merged("albums.share_links", "ShareRefused")
    try:
        create_memory_link(conn, OWNER, group_id,
                           link_options(login=login, password=password), datetime.now(tz=UTC))
    except refused as refusal:
        return str(refusal)
    return None


def _player_public_url(settings) -> str | None:
    return merged("web.share_api", "player_public_url")(settings)




@pytest.mark.parametrize(("login", "password", "reason"), [
    pytest.param("anna.k", None, "password", id="a-login-without-a-password"),
    pytest.param(None, "lake-house-2025", "login", id="a-password-without-a-login"),
    pytest.param("anna.k", "seven-c", "password", id="a-password-of-seven-characters"),
    pytest.param("ab", GOOD_PASSWORD, "login", id="a-login-of-two-characters"),
    pytest.param("a" * 33, GOOD_PASSWORD, "login", id="a-login-of-thirty-three-characters"),
    pytest.param("anna k", GOOD_PASSWORD, "login", id="a-login-with-a-space"),
    pytest.param("anna@home", GOOD_PASSWORD, "login", id="a-login-with-an-at-sign"),
])
def test_the_store_refuses_a_bad_login_or_password_with_its_reason_and_makes_no_share(
    conn, library, login, password, reason,
):
    refused = _refusal(conn, library.film, login, password)

    assert refused is not None and reason in refused.lower()
    assert share_rows(conn) == 0


@pytest.mark.parametrize("login", [
    pytest.param("abc", id="three-characters"),
    pytest.param("z" * 32, id="thirty-two-characters"),
    pytest.param("a.b_c-9", id="dot-underscore-dash-digit"),
])
def test_a_login_at_the_edge_of_the_allowed_form_and_an_eight_character_password_make_a_share(
    conn, library, login,
):
    link = create_memory_link(conn, OWNER, library.film,
                              link_options(login=login, password=GOOD_PASSWORD),
                              datetime.now(tz=UTC))

    assert link.login == login
    assert link.has_password is True
    assert share_rows(conn) == 1




def test_the_configured_public_address_wins_over_the_quick_tunnel(settings, quick_tunnel):
    configured = settings.model_copy(update={"tunnel_metrics_url": quick_tunnel})

    assert _player_public_url(configured) in (PUBLIC_URL, f"{PUBLIC_URL}/")


def test_without_a_configured_address_the_quick_tunnel_host_is_the_address(
    settings, quick_tunnel,
):
    quick = settings.model_copy(update={"player_public_url": None,
                                        "tunnel_metrics_url": quick_tunnel})

    assert _player_public_url(quick) in (f"https://{QUICK_HOST}", f"https://{QUICK_HOST}/")
