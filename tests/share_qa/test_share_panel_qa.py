"""TECH-84 AC1, AC6, AC7, AC9: the Share panel of a ready film creates, lists and revokes
links, and the link plays in the player app with no ivms777 session."""

from datetime import UTC, datetime, timedelta

import jwt
from fastapi.testclient import TestClient

from tests.share_qa.support import (
    AUDIO,
    CLOSED_METRICS,
    EN_TIMELINE,
    QUICK_HOST,
    RU_TIMELINE,
    RUSSIAN,
    assert_link_dead,
    detail_bytes,
    link_tokens,
    open_share,
    share_rows,
    share_settings,
)
from web.app import create_app

HTMX = {"HX-Request": "true"}
NO_PASSWORD = {"login": "", "password": ""}


def _create(client: TestClient, key: str = "memory-0", lang: str = "en", **form: object):
    data: dict[str, object] = {"lang": lang, "days": 7, **NO_PASSWORD}
    data.update(form)
    return client.post(f"/feed/{key}/share?lang={lang}", data=data, headers=HTMX)


def _only_token(text: str, base: str | None = None) -> str:
    tokens = link_tokens(text) if base is None else link_tokens(text, base)
    assert len(tokens) == 1, f"expected one share link, found {tokens}"
    return tokens[0]


def _share_id(token: str) -> str:
    return str(jwt.decode(token, options={"verify_signature": False})["sub"])


def _plays(player: TestClient, token: str, timeline: dict) -> None:
    answer = player.get(f"/s/{token}/timeline.json")
    assert answer.status_code == 200
    assert answer.json() == timeline


def _expiry_days(conn, share_id: str) -> timedelta:
    row = conn.execute("SELECT created_at, expires_at FROM film_shares WHERE id = ?",
                       (share_id,)).fetchone()
    assert row is not None, "the share has no row"
    created, expires = (datetime.fromisoformat(row[column])
                        for column in ("created_at", "expires_at"))
    return (expires.replace(tzinfo=expires.tzinfo or UTC)
            - created.replace(tzinfo=created.tzinfo or UTC))


# --- AC1: create on the film page, play in the player --------------------------------


def test_a_link_made_on_the_russian_film_plays_that_film_in_russian_in_the_player(
    app_client, player,
):
    token = _only_token(_create(app_client, lang="ru").text)

    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert RUSSIAN.title in page.text
    assert "feed-gl.js" in page.text
    _plays(player, token, RU_TIMELINE)
    for kind in ("music", "narration"):
        audio = player.get(f"/s/{token}/audio/{kind}")
        assert audio.status_code == 200
        assert audio.content == AUDIO[("film", "ru", kind)]
    photo = player.get(f"/s/{token}/photo/2")
    assert photo.status_code == 200
    assert photo.content == detail_bytes(2)


def test_a_link_made_on_the_english_film_plays_the_english_film(app_client, player):
    token = _only_token(_create(app_client, lang="en").text)

    _plays(player, token, EN_TIMELINE)
    assert (player.get(f"/s/{token}/audio/narration").content
            == AUDIO[("film", "en", "narration")])


def test_a_share_of_an_unknown_memory_answers_404_and_makes_no_link(app_client, conn):
    answer = _create(app_client, key="memory-9")

    assert answer.status_code == 404
    assert share_rows(conn) == 0


# --- AC6: the expiry choice ----------------------------------------------------------


def test_a_link_made_without_an_expiry_choice_lasts_seven_days(app_client, conn):
    answer = app_client.post("/feed/memory-0/share?lang=en", data={"lang": "en", **NO_PASSWORD},
                             headers=HTMX)

    token = _only_token(answer.text)
    assert _expiry_days(conn, _share_id(token)) == timedelta(days=7)


def test_a_link_made_with_thirty_days_lasts_thirty_days(app_client, conn):
    token = _only_token(_create(app_client, days=30).text)

    assert _expiry_days(conn, _share_id(token)) == timedelta(days=30)


def test_an_expiry_outside_the_choices_is_refused_and_makes_no_link(app_client, conn):
    answer = _create(app_client, days=2)

    assert link_tokens(answer.text) == []
    assert share_rows(conn) == 0
    assert answer.status_code in (200, 400, 422)
    assert "30" in answer.text


# --- AC5 at the panel: a half pair makes no link -------------------------------------


def test_a_login_without_a_password_at_the_panel_makes_no_link_and_says_why(app_client, conn):
    answer = _create(app_client, login="anna.k", password="")

    assert share_rows(conn) == 0
    assert link_tokens(answer.text) == []
    assert "password" in answer.text.lower()
    assert answer.status_code in (200, 400, 422)


# --- AC7: list, copy, revoke; another account sees nothing ---------------------------


def test_the_panel_lists_the_films_active_links_and_revoke_stops_one_at_once(
    app_client, player,
):
    first = _only_token(_create(app_client).text)
    _create(app_client)
    listed = link_tokens(app_client.get("/feed/memory-0/share?lang=en", headers=HTMX).text)
    assert len(listed) == 2 and first in listed
    second = next(token for token in listed if token != first)

    revoked = app_client.post(f"/feed/memory-0/share/{_share_id(first)}/revoke", headers=HTMX)

    assert revoked.status_code == 200
    assert link_tokens(app_client.get("/feed/memory-0/share?lang=en", headers=HTMX).text) == [
        second]
    assert_link_dead(player, first)
    _plays(player, second, EN_TIMELINE)


def test_the_panel_of_one_language_does_not_list_the_links_of_another(app_client):
    english = _only_token(_create(app_client, lang="en").text)
    russian = _only_token(_create(app_client, lang="ru").text)

    listed = link_tokens(app_client.get("/feed/memory-0/share?lang=ru", headers=HTMX).text)

    assert listed == [russian]
    assert english not in listed


def test_another_account_cannot_see_or_create_a_share_of_the_memory(other_app_client, conn):
    panel = other_app_client.get("/feed/memory-1/share?lang=en", headers=HTMX)
    created = _create(other_app_client, key="memory-1")

    assert panel.status_code == 404
    assert created.status_code == 404
    assert share_rows(conn) == 0


def test_another_account_cannot_revoke_a_share_of_the_memory(
    settings, conn, library, other_app_client, player,
):
    share, token = open_share(conn, settings, library.film)

    for key in ("memory-0", "memory-1"):
        answer = other_app_client.post(f"/feed/{key}/share/{share.id}/revoke", headers=HTMX)
        assert answer.status_code == 404, key

    assert share_rows(conn) == 1
    _plays(player, token, EN_TIMELINE)


# --- AC9: the address of the link ----------------------------------------------------


def test_without_a_configured_address_the_link_uses_the_quick_tunnel_host(
    settings, library, fake_models, quick_tunnel,
):
    quick = share_settings(settings.data_dir, player_public_url=None,
                           tunnel_metrics_url=quick_tunnel)
    with TestClient(create_app(quick)) as client:
        answer = _create(client)

    _only_token(answer.text, base=f"https://{QUICK_HOST}")


def test_with_no_reachable_player_the_panel_says_how_to_start_it_and_makes_no_link(
    settings, conn, library, fake_models,
):
    unreachable = share_settings(settings.data_dir, player_public_url=None,
                                 tunnel_metrics_url=CLOSED_METRICS)
    with TestClient(create_app(unreachable)) as client:
        panel = client.get("/feed/memory-0/share?lang=en", headers=HTMX)
        created = _create(client)

    assert panel.status_code == 200
    assert "make player" in panel.text
    assert "make player" in created.text
    assert "/s/" not in created.text
    assert share_rows(conn) == 0
