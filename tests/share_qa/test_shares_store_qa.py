"""TECH-84 AC5, AC6, AC9: the share store refuses bad links, sets the chosen expiry, and
the app finds the player's public address."""

from datetime import timedelta

import pytest

from feed.shares import ShareRefused, create_share
from tests.share_qa.support import OWNER, PUBLIC_URL, QUICK_HOST, share_rows
from web.shares_api import player_public_url

GOOD_PASSWORD = "eight-ch"


def _refusal(conn, group_id: int, **link: object) -> str | None:
    """The reason `create_share` gives for `link`, or None when it made the share."""
    values: dict[str, object] = {"days": 7, "login": None, "password": None}
    values.update(link)
    try:
        create_share(conn, OWNER, group_id, "en", **values)
    except ShareRefused as refusal:
        return str(refusal)
    return None


# --- AC5: the login and the password ---------------------------------------------------


def test_a_login_without_a_password_is_refused_and_no_share_is_made(conn, library):
    reason = _refusal(conn, library.film, login="anna.k", password=None)

    assert reason is not None and "password" in reason.lower()
    assert share_rows(conn) == 0


def test_a_password_without_a_login_is_refused_and_no_share_is_made(conn, library):
    reason = _refusal(conn, library.film, login=None, password="lake-house-2025")

    assert reason is not None and "login" in reason.lower()
    assert share_rows(conn) == 0


def test_a_password_shorter_than_eight_characters_is_refused(conn, library):
    reason = _refusal(conn, library.film, login="anna.k", password="seven-c")

    assert reason is not None and "password" in reason.lower()
    assert share_rows(conn) == 0


@pytest.mark.parametrize("login", [
    pytest.param("ab", id="two-characters"),
    pytest.param("a" * 33, id="thirty-three-characters"),
    pytest.param("anna k", id="a-space"),
    pytest.param("anna@home", id="an-at-sign"),
])
def test_a_login_outside_the_allowed_form_is_refused(conn, library, login):
    reason = _refusal(conn, library.film, login=login, password=GOOD_PASSWORD)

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
    share = create_share(conn, OWNER, library.film, "en", days=7, login=login,
                         password=GOOD_PASSWORD)

    assert share.login == login
    assert share.has_password is True
    assert share_rows(conn) == 1


# --- AC6: the expiry -----------------------------------------------------------------


@pytest.mark.parametrize("days", [1, 7, 30])
def test_a_share_expires_after_the_chosen_number_of_days(conn, library, days):
    share = create_share(conn, OWNER, library.film, "en", days=days, login=None, password=None)

    assert share.expires_at - share.created_at == timedelta(days=days)
    assert share.group_id == library.film and share.language == "en"
    assert share_rows(conn) == 1


@pytest.mark.parametrize("days", [0, 2, 365, -7])
def test_any_other_number_of_days_is_refused_and_no_share_is_made(conn, library, days):
    reason = _refusal(conn, library.film, days=days)

    assert reason is not None
    assert share_rows(conn) == 0


# --- AC9: the public address ---------------------------------------------------------


def test_the_configured_public_address_wins_over_the_quick_tunnel(settings, quick_tunnel):
    configured = settings.model_copy(update={"tunnel_metrics_url": quick_tunnel})

    assert player_public_url(configured) in (PUBLIC_URL, f"{PUBLIC_URL}/")


def test_without_a_configured_address_the_quick_tunnel_host_is_the_address(
    settings, quick_tunnel,
):
    quick = settings.model_copy(update={"player_public_url": None,
                                        "tunnel_metrics_url": quick_tunnel})

    assert player_public_url(quick) in (f"https://{QUICK_HOST}", f"https://{QUICK_HOST}/")

