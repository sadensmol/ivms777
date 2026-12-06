"""TECH-76 AC8: a tribute about "me" is written in the first person, told by me, and its
title still names me; Retell does the same; a tribute about anyone else is written as
before (design §11)."""

from albums.memories_build import rebuild_memory
from albums.tribute import compose_tribute
from ingest.people import Relation, get_person, me_person, set_relation
from tests.test_tribute_qa import (
    CAKE_TEXT,
    LEGEND_TEXT,
    LEGEND_TITLE,
    MODEL,
    OWNER,
    SIGNATURE,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
)

SERGEY = "Sergey"
ANNA = "Anna"


def _writing_prompt(model: TributeModel) -> str:
    return model.writing_prompts[0].casefold().replace("-", " ")


def test_a_tribute_about_me_is_written_in_the_first_person_and_its_title_names_me(conn):
    sergey = add_person_photos(conn, SERGEY, {1: 0, 2: 1, 3: 2})
    set_relation(conn, OWNER, sergey, Relation.ME)
    model = TributeModel({SERGEY: answer(LEGEND_TITLE, LEGEND_TEXT, [1, 2, 3])})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, sergey),
                              [1, 2, 3], signature=SIGNATURE)

    prompt = _writing_prompt(model)
    assert "first person" in prompt
    assert SERGEY.casefold() in prompt
    assert tribute is not None
    assert SERGEY in tribute.title


def test_retelling_a_tribute_about_me_asks_for_the_first_person(conn):
    sergey = add_person_photos(conn, SERGEY, {1: 0, 2: 1, 3: 2})
    group_id = store_tribute(conn, title="Sergey at sea", description="Waves.",
                             photo_ids=[1, 2], person_id=sergey, person_name=SERGEY)
    set_relation(conn, OWNER, sergey, Relation.ME)
    model = TributeModel({SERGEY: answer(LEGEND_TITLE, LEGEND_TEXT, [3, 2, 1])})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert "first person" in _writing_prompt(model)


def test_a_tribute_about_my_wife_is_written_as_before(conn):
    sergey = add_person_photos(conn, SERGEY, {1: 0, 2: 1})
    anna = add_person_photos(conn, ANNA, {3: 2, 4: 3, 5: 4})
    set_relation(conn, OWNER, sergey, Relation.ME)
    set_relation(conn, OWNER, anna, Relation.WIFE)
    me = me_person(conn, OWNER)
    assert me is not None and me.id == sergey
    model = TributeModel({ANNA: answer("Anna and the cake", CAKE_TEXT, [3, 4, 5])})

    compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna), [3, 4, 5],
                    signature=SIGNATURE)

    prompt = _writing_prompt(model)
    assert "funny" in prompt and "birthday" in prompt
    assert "first person" not in prompt
