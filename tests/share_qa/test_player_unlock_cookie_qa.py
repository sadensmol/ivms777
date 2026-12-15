"""TECH-84 regression: only a cookie the player itself set on the right login and password
unlocks a link. The link's own token and a forged cookie do not, and a link that does not
work sets no cookie."""

from datetime import UTC, datetime, timedelta

import jwt

from tests.share_qa.support import LOGIN, PASSWORD, media_paths, open_link

WRONG_KEY = b"not-the-share-secret-not-the-key"


def _cookie_names(player, token: str) -> list[str]:
    """The cookie names the unlock sets, learnt from a real unlock of `token`."""
    answer = player.post(f"/s/{token}/unlock", data={"login": LOGIN, "password": PASSWORD},
                         follow_redirects=False)
    assert answer.status_code == 303
    names = list(player.cookies.keys())
    assert names, "the unlock set no cookie"
    player.cookies.clear()
    return names


def _assert_still_locked(player, token: str, cookie: str) -> None:
    for path in media_paths(token):
        answer = player.get(path, headers={"Cookie": cookie})
        assert answer.status_code == 401, path


def test_the_links_own_token_sent_as_the_unlock_cookie_does_not_unlock(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    names = _cookie_names(player, token)

    _assert_still_locked(player, token, "; ".join(f"{name}={token}" for name in names))


def test_an_unlock_cookie_signed_with_another_key_does_not_unlock(
    settings, conn, library, player,
):
    link, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    names = _cookie_names(player, token)
    expires = int((datetime.now(UTC) + timedelta(hours=1)).timestamp())
    forged = jwt.encode({"sub": str(link.id), "use": "unlock", "exp": expires}, WRONG_KEY,
                        algorithm="HS256")

    _assert_still_locked(player, token, "; ".join(f"{name}={forged}" for name in names))


def test_an_unlock_of_a_link_that_does_not_work_answers_404_and_sets_no_cookie(
    settings, conn, library, player,
):
    answer = player.post("/s/not-a-token/unlock", data={"login": LOGIN, "password": PASSWORD},
                         follow_redirects=False)

    assert answer.status_code == 404
    assert "set-cookie" not in answer.headers
