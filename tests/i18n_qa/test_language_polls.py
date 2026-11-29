"""Regression guards for reviewer-2 B4: after a language switch in another tab, an htmx
request that is not a boosted nav click is answered as usual. It is never marked stale
and never told to reload, so work running in the page goes on."""

from tests.i18n_qa.support import store_language

STALE = {"HX-Request": "true", "X-UI-Language": "en"}
MOVES = ("X-UI-Language-Stale", "HX-Refresh", "HX-Redirect", "HX-Location")


def _assert_answered_in_place(response) -> None:
    assert response.status_code == 200
    for header in MOVES:
        assert header not in response.headers, header


def test_a_stale_album_film_poll_is_answered_in_place(client):
    store_language(client, "ru")

    _assert_answered_in_place(client.get("/organize?by=memories", headers=STALE))


def test_a_stale_filter_fragment_is_answered_in_place(client):
    store_language(client, "ru")

    response = client.get("/library?t_setting=beach&sort=year_desc", headers=STALE)

    _assert_answered_in_place(response)
    assert 'id="grid"' in response.text
