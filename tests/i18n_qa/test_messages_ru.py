"""AC6: with Russian chosen, the refusals the UI shows are Russian, with their names
and numbers filled in."""

from tests.i18n_qa.support import has_cyrillic, store_language

NAME = "Ann"


def _refuse_taken_name(client):
    assert client.post("/people", data={"name": NAME}).status_code == 200
    return client.post("/people", data={"name": NAME})


def test_a_taken_person_name_is_refused_in_russian_with_the_name(client):
    store_language(client, "ru")

    response = _refuse_taken_name(client)

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert NAME in detail
    assert has_cyrillic(detail), detail
    assert "already exists" not in detail


def test_an_empty_person_name_is_refused_in_russian(client):
    store_language(client, "ru")

    response = client.post("/people", data={"name": "   "})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert has_cyrillic(detail), detail
    assert detail != "Give the person a name."
