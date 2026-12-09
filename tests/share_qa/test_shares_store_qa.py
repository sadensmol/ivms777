"""TECH-84 AC5, AC9: the share store refuses a bad login or password before it writes,
and the app finds the player's public address."""

from datetime import UTC, datetime

import pytest

from albums.share_links import create_memory_link
from tests.share_qa.support import OWNER, PUBLIC_URL, QUICK_HOST, link_options, merged, share_rows

GOOD_PASSWORD = "eight-ch"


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


# --- AC5: the login and the password -------------------------------------------------


def test_a_login_without_a_password_is_refused_and_no_share_is_made(conn, library):
    reason = _refusal(conn, library.film, "anna.k", None)

    assert reason is not None and "password" in reason.lower()
    assert share_rows(conn) == 0


def test_a_password_without_a_login_is_refused_and_no_share_is_made(conn, library):
    reason = _refusal(conn, library.film, None, "lake-house-2025")

    assert reason is not None and "login" in reason.lower()
    assert share_rows(conn) == 0


def test_a_password_shorter_than_eight_characters_is_refused(conn, library):
    reason = _refusal(conn, library.film, "anna.k", "seven-c")

    assert reason is not None and "password" in reason.lower()
    assert share_rows(conn) == 0


@pytest.mark.parametrize("login", [
    pytest.param("ab", id="two-characters"),
    pytest.param("a" * 33, id="thirty-three-characters"),
    pytest.param("anna k", id="a-space"),
    pytest.param("anna@home", id="an-at-sign"),
])
def test_a_login_outside_the_allowed_form_is_refused(conn, library, login):
    reason = _refusal(conn, library.film, login, GOOD_PASSWORD)

    assert reason is not None and "login" in reason.lower()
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


# --- AC9: the public address ---------------------------------------------------------


def test_the_configured_public_address_wins_over_the_quick_tunnel(settings, quick_tunnel):
    configured = settings.model_copy(update={"tunnel_metrics_url": quick_tunnel})

    assert _player_public_url(configured) in (PUBLIC_URL, f"{PUBLIC_URL}/")


def test_without_a_configured_address_the_quick_tunnel_host_is_the_address(
    settings, quick_tunnel,
):
    quick = settings.model_copy(update={"player_public_url": None,
                                        "tunnel_metrics_url": quick_tunnel})

    assert _player_public_url(quick) in (f"https://{QUICK_HOST}", f"https://{QUICK_HOST}/")
