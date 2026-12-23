"""TECH-84 AC3, AC4, AC5, AC6, AC8, AC11: what the player answers for good, bad, locked
and expired links, which photos a link opens, the people-name rule and the headers."""

import re
from datetime import UTC, datetime

import jwt
import pytest

from albums.memory_store import delete_memory
from albums.share_links import revoke_link
from tests.factories import add_face, add_face_group, add_person
from tests.share_qa.support import (
    EN_TIMELINE,
    FOREIGN_PHOTO,
    LOGIN,
    OTHER_FILM_PHOTO,
    OWNER,
    PASSWORD,
    REGENERATED_TIMELINE,
    TITLE,
    assert_link_dead,
    assert_no_film_data,
    detail_bytes,
    media_paths,
    merged,
    open_link,
    ready_film,
    share_rows,
)

WRONG_KEY = b"not-the-share-secret-not-the-key"
PERSON = "Anna Petrova"


def _parts(token: str) -> list[str]:
    parts = token.split(".")
    assert len(parts) == 3, f"not a JWT: {token!r}"
    return parts


def _real_secret(settings) -> bytes:
    secret = merged("albums.share_links", "share_secret")(settings, create=True)
    assert secret is not None, "the app made no share key"
    return secret


def _plays(player, token: str, timeline: dict) -> None:
    answer = player.get(f"/s/{token}/timeline.json?lang=en")
    assert answer.status_code == 200
    assert answer.json() == timeline


def _assert_locked(client, token: str) -> None:
    for path in media_paths(token):
        answer = client.get(path)
        assert answer.status_code == 401, path
        assert_no_film_data(answer.content)


def _assert_login_form(page) -> None:
    assert re.search(r'action="[^"]*/unlock"', page.text)
    assert 'name="login"' in page.text and 'name="password"' in page.text
    assert TITLE not in page.text
    assert "feed-gl.js" not in page.text


def _unlock(client, token: str, login: str, password: str):
    return client.post(f"/s/{token}/unlock", data={"login": login, "password": password},
                       follow_redirects=False)


# --- AC3: a token that does not work -------------------------------------------------


def test_a_good_link_answers_the_page_and_every_media_url(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    for path in media_paths(token):
        assert player.get(path).status_code == 200, path


def test_a_token_signed_with_another_key_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": str(link.id)}, WRONG_KEY, algorithm="HS256"))


def test_a_token_whose_payload_names_another_link_does_not_work(
    settings, conn, library, player,
):
    _, own = open_link(conn, settings, library.film)
    _, other = open_link(conn, settings, library.other_film)
    header, _, signature = _parts(own)

    assert_link_dead(player, f"{header}.{_parts(other)[1]}.{signature}")


def test_an_unsigned_token_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": str(link.id)}, None, algorithm="none"))


def test_a_signed_token_for_an_unknown_link_does_not_work(settings, conn, library, player):
    open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": "999999"}, _real_secret(settings),
                                        algorithm="HS256"))


def test_a_signed_token_past_its_own_expiry_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)
    claims = {"sub": str(link.id), "exp": int(datetime.now(tz=UTC).timestamp()) - 3600}

    assert_link_dead(player, jwt.encode(claims, _real_secret(settings), algorithm="HS256"))


def test_a_revoked_link_does_not_work(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    assert revoke_link(conn, OWNER, link.id) is True
    assert_link_dead(player, token)


def test_the_links_stored_token_does_not_work_on_the_player(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    assert_link_dead(player, link.token)


def test_a_token_that_is_not_a_jwt_does_not_work(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    assert_link_dead(player, "not-a-token")


# --- AC6: after the expiry -----------------------------------------------------------


def test_a_link_past_its_expiry_date_does_not_work(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)
    conn.execute("UPDATE share_links SET expires_at = '2001-01-01T00:00:00Z' WHERE id = ?",
                 (link.id,))

    assert_link_dead(player, token)


# --- AC4: only its own link's photos -------------------------------------------------


def test_a_link_opens_the_photographs_of_its_memory(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    for photo_id in (1, 4):
        answer = player.get(f"/s/{token}/img/{photo_id}?size=detail")
        assert answer.status_code == 200, photo_id
        assert answer.content == detail_bytes(photo_id)


@pytest.mark.parametrize("photo_id", [
    pytest.param(OTHER_FILM_PHOTO, id="a-photo-of-another-memory"),
    pytest.param(FOREIGN_PHOTO, id="a-photo-of-another-account"),
    pytest.param(999, id="no-such-photo"),
])
def test_a_photo_outside_the_link_answers_404(settings, conn, library, player, photo_id):
    _, token = open_link(conn, settings, library.film)

    for path in (f"/s/{token}/img/{photo_id}?size=detail", f"/s/{token}/photo/{photo_id}"):
        answer = player.get(path)
        assert answer.status_code == 404, path
        assert answer.content != detail_bytes(photo_id)
    assert player.get(f"/s/{token}/img/1").status_code == 200


def test_an_audio_kind_other_than_music_or_narration_answers_404(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}/audio/voice?lang=en").status_code == 404
    assert player.get(f"/s/{token}/audio/music?lang=en").status_code == 200


def test_a_viewer_who_opened_a_link_reaches_no_owner_route_on_the_player(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)
    assert player.get(f"/s/{token}").status_code == 200

    answers = {
        path: player.get(path)
        for path in ("/", "/library", "/organize", "/shares", "/login", "/photo/1", "/thumb/1")
    }
    made = player.post("/shares", data={"by": "memories", "key": "memory-0"})

    for path, answer in [*answers.items(), ("POST /shares", made)]:
        assert answer.status_code == 404, path
        assert answer.content != detail_bytes(1), path
    assert share_rows(conn) == 1


# --- AC5: a link with a login and a password -----------------------------------------


def test_a_locked_link_shows_the_login_form_and_its_media_answer_401_on_the_player(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    _assert_login_form(player.get(f"/s/{token}"))
    _assert_locked(player, token)


def test_a_locked_link_shows_the_login_form_and_its_media_answer_401_on_the_lan(
    settings, conn, library, app_client,
):
    link, _ = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    _assert_login_form(app_client.get(f"/s/{link.token}"))
    _assert_locked(app_client, link.token)


def test_a_wrong_login_and_a_wrong_password_get_one_and_the_same_refusal(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    wrong_login = "boris.m"

    by_login = _unlock(player, token, wrong_login, PASSWORD)
    by_password = _unlock(player, token, LOGIN, "lake-house-2024")

    assert by_login.status_code == 401
    assert by_password.status_code == 401
    assert (by_login.text.replace(wrong_login, "<login>")
            == by_password.text.replace(LOGIN, "<login>"))
    assert 'name="password"' in by_login.text
    _assert_locked(player, token)


def test_the_right_login_and_password_unlock_the_link(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    unlocked = _unlock(player, token, LOGIN, PASSWORD)

    assert unlocked.status_code == 303
    assert unlocked.headers["location"].endswith(f"/s/{token}")
    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert TITLE in page.text
    _plays(player, token, EN_TIMELINE)


def test_the_unlock_of_one_link_does_not_open_another(settings, conn, library, player):
    _, first = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    _, second = open_link(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)
    assert _unlock(player, first, LOGIN, PASSWORD).status_code == 303
    cookies = "; ".join(f"{name}={value}" for name, value in player.cookies.items())
    assert cookies, "the unlock set no cookie"
    player.cookies.clear()

    for path in media_paths(second, photo_id=OTHER_FILM_PHOTO):
        assert player.get(path, headers={"Cookie": cookies}).status_code == 401, path


# --- AC8: the people-name rule, regenerated films, memory delete ---------------------


def _name_the_face_on_photo_1(conn) -> None:
    person = add_person(conn, owner_id=OWNER, name=PERSON)
    add_face(conn, photo_id=1, group_id=add_face_group(conn, owner_id=OWNER, person_id=person),
             vector=[0.1] * 8)


def test_with_names_off_the_player_withholds_the_title_and_films_as_the_lan_does(
    settings, conn, library, player, app_client,
):
    _name_the_face_on_photo_1(conn)
    link, token = open_link(conn, settings, library.film, show_names=False)

    on_player = player.get(f"/s/{token}")
    on_lan = app_client.get(f"/s/{link.token}")

    assert on_player.status_code == 200 and on_lan.status_code == 200
    assert TITLE not in on_player.text and TITLE not in on_lan.text
    assert player.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert app_client.get(f"/s/{link.token}/timeline.json?lang=en").status_code == 404


def test_with_names_on_the_player_shows_the_title_and_plays_the_film(
    settings, conn, library, player,
):
    _name_the_face_on_photo_1(conn)
    _, token = open_link(conn, settings, library.film, show_names=True)

    assert TITLE in player.get(f"/s/{token}").text
    _plays(player, token, EN_TIMELINE)


def test_a_link_plays_the_regenerated_film(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    ready_film(conn, library.film, "film", "en", REGENERATED_TIMELINE)

    _plays(player, token, REGENERATED_TIMELINE)


def test_deleting_the_memory_deletes_its_links_and_the_link_stops(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    assert delete_memory(conn, OWNER, library.film) is True

    assert share_rows(conn) == 0
    assert_link_dead(player, token)


# --- AC11: plan 31's headers on every player answer ----------------------------------


def _assert_viewer_headers(answer) -> None:
    assert "no-store" in answer.headers.get("cache-control", "")
    assert answer.headers.get("referrer-policy") == "same-origin"
    assert "noindex" in answer.headers.get("x-robots-tag", "")


def test_the_player_page_carries_plan_31s_headers_and_only_plays(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    page = player.get(f"/s/{token}")

    assert page.status_code == 200
    _assert_viewer_headers(page)
    for marker in ('id="download"', "feed-notes", "/prepare", "/feed/", "/thumb/"):
        assert marker not in page.text, marker


def test_every_other_player_answer_carries_plan_31s_headers(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)
    _, locked = open_link(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)

    answers = [player.get(path) for path in media_paths(token)]
    answers.append(player.get(f"/s/{token}/photo/1"))
    answers.append(player.get("/s/not-a-token"))
    answers.append(player.get(f"/s/{locked}"))
    answers.append(player.get(f"/s/{locked}/img/{OTHER_FILM_PHOTO}"))
    answers.append(_unlock(player, locked, LOGIN, "wrong-password"))
    answers.append(_unlock(player, locked, LOGIN, PASSWORD))

    for answer in answers:
        assert answer.status_code != 500
        _assert_viewer_headers(answer)
