"""TECH-76 AC1, AC3: with Russian chosen, the person page and the People card name "me"
«Это я» and a relation in Russian («Жена»)."""

from ingest.people import Relation, set_relation
from tests.factories import add_person
from tests.i18n_qa.support import OWNER, main, store_language
from tests.test_web_people_relation_qa import _card, _shows


def _person(client, name: str, relation: Relation) -> int:
    conn = client.app.state.context.conn
    person_id = add_person(conn, name=name)
    set_relation(conn, OWNER, person_id, relation)
    return person_id


def test_me_is_named_in_russian_on_the_page_and_the_card(client):
    store_language(client, "ru")
    sergey = _person(client, "Сергей", Relation.ME)

    page = main(client.get(f"/people/{sergey}").text)

    assert _shows(page, "Это я")
    assert _shows(_card(client, sergey), "Это я")


def test_a_relation_is_named_in_russian_on_the_page_and_the_card(client):
    store_language(client, "ru")
    anna = _person(client, "Анна", Relation.WIFE)

    page = main(client.get(f"/people/{anna}").text)

    assert _shows(page, "Жена")
    assert _shows(_card(client, anna), "Жена")
