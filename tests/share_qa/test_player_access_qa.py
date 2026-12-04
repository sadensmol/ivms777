"""TECH-84 AC3, AC4, AC5, AC6, AC8, AC11: what the player app answers for good, bad,
locked and not-ready links, and which film files a link opens."""

import re
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from albums.memory_store import delete_memory
from feed.shares import FilmShare, revoke_share, share_secret
from feed.store import Presentation, save_presentation
from tests.share_qa.support import (
    AUDIO,
    EN_TIMELINE,
    FOREIGN_PHOTO,
    LOGIN,
    NOT_AVAILABLE,
    OTHER_FILM_PHOTO,
    OWNER,
    PASSWORD,
    REGENERATED_TIMELINE,
    TITLE,
    UNSHOT_PHOTO,
    assert_link_dead,
    assert_no_film_data,
    detail_bytes,
    media_paths,
    open_share,
    ready_film,
    share_rows,
    shots,
    token_for,
    visible_text,
)

WRONG_KEY = b"not-the-share-secret-not-the-key"


def _claims(share: FilmShare) -> dict[str, object]:
    return {"sub": share.id, "exp": int(share.expires_at.timestamp())}


def _parts(token: str) -> list[str]:
    parts = token.split(".")
    assert len(parts) == 3, f"not a JWT: {token!r}"
    return parts


def _real_secret(settings) -> bytes:
    secret = share_secret(settings, create=True)
    assert secret is not None, "the app made no share secret"
    return secret


def _plays(player, token: str, timeline: dict) -> None:
    answer = player.get(f"/s/{token}/timeline.json")
    assert answer.status_code == 200
    assert answer.json() == timeline


def _assert_locked(player, token: str) -> None:
    for path in media_paths(token):
        answer = player.get(path)
        assert answer.status_code == 401, path
        assert_no_film_data(answer.content)


def _unlock(player, token: str, login: str, password: str):
    return player.post(f"/s/{token}/unlock", data={"login": login, "password": password},
                       follow_redirects=False)


# --- AC3: a link that does not work --------------------------------------------------


def test_a_good_link_answers_the_page_and_every_media_url(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    for path in media_paths(token):
        assert player.get(path).status_code == 200, path


def test_a_token_signed_with_another_key_does_not_work(settings, conn, library, player):
    share, _ = open_share(conn, settings, library.film)

    assert_link_dead(player, jwt.encode(_claims(share), WRONG_KEY, algorithm="HS256"))


def test_a_token_whose_payload_names_another_share_does_not_work(
    settings, conn, library, player,
):
    _, own = open_share(conn, settings, library.film)
    _, other = open_share(conn, settings, library.other_film)
    header, _, signature = _parts(own)

    assert_link_dead(player, f"{header}.{_parts(other)[1]}.{signature}")


def test_an_unsigned_token_does_not_work(settings, conn, library, player):
    share, _ = open_share(conn, settings, library.film)

    assert_link_dead(player, jwt.encode(_claims(share), None, algorithm="none"))


def test_a_signed_token_for_an_unknown_share_does_not_work(settings, conn, library, player):
    now = datetime.now(tz=UTC)
    unknown = FilmShare(id="no-such-share", owner_id=OWNER, group_id=library.film,
                        language="en", login=None, has_password=False, created_at=now,
                        expires_at=now + timedelta(days=7))

    assert_link_dead(player, token_for(settings, unknown))


def test_a_signed_token_past_its_own_expiry_does_not_work(settings, conn, library, player):
    share, _ = open_share(conn, settings, library.film)
    claims = {"sub": share.id, "exp": int(datetime.now(tz=UTC).timestamp()) - 3600}

    assert_link_dead(player, jwt.encode(claims, _real_secret(settings), algorithm="HS256"))


def test_a_revoked_link_does_not_work(settings, conn, library, player):
    share, token = open_share(conn, settings, library.film)

    assert revoke_share(conn, OWNER, share.id) is True
    assert_link_dead(player, token)


def test_a_token_that_is_not_a_jwt_does_not_work(player, library):
    assert_link_dead(player, "not-a-token")


# --- AC6: after the expiry -----------------------------------------------------------


def test_a_share_past_its_expiry_does_not_work(settings, conn, library, player):
    share, token = open_share(conn, settings, library.film)
    stored = conn.execute("SELECT expires_at FROM film_shares WHERE id = ?",
                          (share.id,)).fetchone()
    assert stored is not None, "the share has no row"
    conn.execute("UPDATE film_shares SET expires_at = ? WHERE id = ?",
                 (re.sub(r"^\d{4}", "2001", stored["expires_at"]), share.id))

    assert_link_dead(player, token)


# --- AC4: only its own film ----------------------------------------------------------


def test_a_link_opens_the_photographs_of_its_films_shots(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film)

    for photo_id in (1, 2):
        answer = player.get(f"/s/{token}/photo/{photo_id}")
        assert answer.status_code == 200, photo_id
        assert answer.content == detail_bytes(photo_id)


@pytest.mark.parametrize("photo_id", [
    pytest.param(UNSHOT_PHOTO, id="the-memorys-photo-in-no-shot"),
    pytest.param(OTHER_FILM_PHOTO, id="a-shot-of-another-film"),
    pytest.param(FOREIGN_PHOTO, id="a-photo-of-another-account"),
    pytest.param(999, id="no-such-photo"),
])
def test_a_photo_outside_the_films_shots_answers_404(
    settings, conn, library, player, photo_id,
):
    _, token = open_share(conn, settings, library.film)

    answer = player.get(f"/s/{token}/photo/{photo_id}")

    assert answer.status_code == 404
    assert answer.content != detail_bytes(photo_id)
    assert player.get(f"/s/{token}/photo/1").status_code == 200


def test_a_photo_of_another_account_answers_404_even_when_a_shot_names_it(
    settings, conn, library, player,
):
    ready_film(conn, library.film, "film", "en", shots(1, FOREIGN_PHOTO))
    _, token = open_share(conn, settings, library.film)

    assert player.get(f"/s/{token}/photo/{FOREIGN_PHOTO}").status_code == 404
    assert player.get(f"/s/{token}/photo/1").status_code == 200


def test_an_audio_kind_other_than_music_or_narration_answers_404(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film)

    answer = player.get(f"/s/{token}/audio/voice")

    assert answer.status_code == 404
    assert player.get(f"/s/{token}/audio/music").content == AUDIO[("film", "en", "music")]


# --- AC5: a link with a login and a password -----------------------------------------


def test_a_locked_link_shows_the_login_form_and_its_media_answer_401(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    page = player.get(f"/s/{token}")

    assert re.search(r'(action|hx-post)="[^"]*unlock"', page.text)
    assert 'name="login"' in page.text and 'name="password"' in page.text
    assert "feed-gl.js" not in page.text
    assert "photo_id" not in page.text
    _assert_locked(player, token)


def test_a_wrong_login_and_a_wrong_password_get_one_and_the_same_refusal(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    wrong_login = "boris.m"

    by_login = _unlock(player, token, wrong_login, PASSWORD)
    by_password = _unlock(player, token, LOGIN, "lake-house-2024")

    assert by_login.status_code == 401
    assert by_password.status_code == 401
    assert (by_login.text.replace(wrong_login, "<login>")
            == by_password.text.replace(LOGIN, "<login>"))
    assert 'name="password"' in by_login.text
    _assert_locked(player, token)


def test_the_right_login_and_password_unlock_the_film(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    unlocked = _unlock(player, token, LOGIN, PASSWORD)

    assert unlocked.status_code == 303
    assert unlocked.headers["location"].endswith(f"/s/{token}")
    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert TITLE in page.text and "feed-gl.js" in page.text
    _plays(player, token, EN_TIMELINE)


def test_the_unlock_of_one_link_does_not_open_another(settings, conn, library, player):
    _, first = open_share(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    _, second = open_share(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)
    assert _unlock(player, first, LOGIN, PASSWORD).status_code == 303
    cookies = "; ".join(f"{name}={value}" for name, value in player.cookies.items())
    assert cookies, "the unlock set no cookie"
    player.cookies.clear()

    for path in media_paths(second, photo_id=OTHER_FILM_PHOTO):
        assert player.get(path, headers={"Cookie": cookies}).status_code == 401, path


# --- AC8: regenerated, not ready, deleted --------------------------------------------


def test_a_link_plays_the_regenerated_film(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film)

    ready_film(conn, library.film, "film", "en", REGENERATED_TIMELINE)

    _plays(player, token, REGENERATED_TIMELINE)


def _assert_not_available(player, token: str) -> None:
    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert NOT_AVAILABLE in page.text
    assert "feed-gl.js" not in page.text
    assert player.get(f"/s/{token}/timeline.json").status_code != 200


def test_a_link_to_a_failed_film_shows_not_available_and_plays_nothing(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film)

    save_presentation(conn, Presentation(
        group_id=library.film, language="en", signature="sig", timeline={},
        music_key=None, narration_key=None, status="failed", error="boom", decisions={}))

    _assert_not_available(player, token)


def test_a_link_to_a_film_that_is_gone_shows_not_available(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film)

    conn.execute("DELETE FROM memory_presentations WHERE group_id = ? AND language = 'en'",
                 (library.film,))

    _assert_not_available(player, token)


def test_deleting_the_memory_deletes_its_shares_and_the_link_stops(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film)

    assert delete_memory(conn, OWNER, library.film) is True

    assert share_rows(conn) == 0
    assert_link_dead(player, token)


# --- AC11: headers, and a page that only plays ---------------------------------------


def _assert_private(answer) -> None:
    assert answer.headers.get("referrer-policy") == "no-referrer"
    assert "noindex" in answer.headers.get("x-robots-tag", "")


def test_the_player_page_is_private_uncached_and_only_plays(settings, conn, library, player):
    _, token = open_share(conn, settings, library.film)

    page = player.get(f"/s/{token}")

    assert page.status_code == 200
    _assert_private(page)
    assert "no-store" in page.headers.get("cache-control", "")
    for marker in ('id="download"', "feed-download", "feed-notes", "notes-panel",
                   "narration-data", "/prepare", "feed-regen", "settings-toggle", "/feed/"):
        assert marker not in page.text, marker
    words = visible_text(page.text)
    for word in ("Download", "Regenerate", "Prepare"):
        assert word not in words, word
    timeline_url = re.search(r'data-timeline="([^"]*)"', page.text)
    photos_url = re.search(r'data-photos="([^"]*)"', page.text)
    assert timeline_url and f"/s/{token}/timeline.json" in timeline_url.group(1)
    assert photos_url and f"/s/{token}/photo" in photos_url.group(1)
    assert f"/s/{token}/audio/music" in page.text
    assert f"/s/{token}/audio/narration" in page.text


def test_every_other_player_answer_carries_the_privacy_headers(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film)
    _, locked = open_share(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)

    answers = [player.get(path) for path in media_paths(token)]
    answers.append(player.get("/s/not-a-token"))
    answers.append(player.get(f"/s/{locked}"))
    answers.append(_unlock(player, locked, LOGIN, "wrong-password"))

    for answer in answers:
        assert answer.status_code != 500
        _assert_private(answer)

