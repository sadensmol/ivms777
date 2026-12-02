"""The person filter helpers (design §9, §9.1): the name match and the owner-scoped ids."""

from search.people import only_filler, people_in_text, person_filter, person_where
from tests.factories import add_person

OWNER = 1
FOREIGN_OWNER = 2


def test_a_name_matches_in_any_case_and_only_as_whole_words(conn):
    anna = add_person(conn, name="Anna")

    assert people_in_text(conn, OWNER, "ANNA by the lake").person_ids == (anna,)
    assert people_in_text(conn, OWNER, "Annabel by the lake").person_ids == ()


def test_a_cyrillic_name_matches_case_blind(conn):
    anya = add_person(conn, name="Аня")

    named = people_in_text(conn, OWNER, "фото АНЯ на море")

    assert named.person_ids == (anya,)
    assert named.rest == "фото на море"


def test_names_come_in_the_order_they_appear(conn):
    anna = add_person(conn, name="Anna")
    bob = add_person(conn, name="Bob")

    named = people_in_text(conn, OWNER, "Bob and Anna")

    assert named.person_ids == (bob, anna)
    assert named.names == ("Bob", "Anna")


def test_another_owners_person_is_never_matched(conn):
    add_person(conn, owner_id=FOREIGN_OWNER, name="Dana")

    assert people_in_text(conn, OWNER, "Dana").person_ids == ()


def test_only_photo_words_and_joiners_are_filler():
    assert only_filler("show me photos of , and")
    assert only_filler("")
    assert not only_filler("photos at the beach")


def test_the_person_param_keeps_only_the_owners_known_ids_once(conn):
    anna = add_person(conn, name="Anna")
    foreign = add_person(conn, owner_id=FOREIGN_OWNER, name="Dana")

    ids = person_filter(conn, OWNER, {"person": f"{anna},x,{anna},99999,{foreign}"})

    assert ids == [anna]


def test_no_person_gives_no_clause():
    assert person_where([]) == ("", [])
