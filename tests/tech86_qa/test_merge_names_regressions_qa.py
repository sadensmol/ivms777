"""TECH-86 regressions of the merge with main: a film told by "me" (TECH-76) calls me and my
relations by their film names, with each relation still attached; and a shared page that
hides names (TECH-65) also hides a nickname (design §3.2, §11.1)."""

import pytest

from albums.share_links import names_people
from feed.build import build_presentation
from ingest.people import Relation, set_nickname, set_relation
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.tech86_qa.support import FIRST_NAME, FULL_NAME, NICKNAME, OWNER, photo_line, told
from tests.test_feed_build import FakeModels
from tests.test_tribute_qa import store_tribute

ME = "Sergey Ivanov"
ME_FIRST = "Sergey"
WIFE = "Anna Smith"
WIFE_NICKNAME = "Annie"
PHOTOS = (1, 2, 3)
LEGEND_TITLE = "The Legend of the Garden Hose"


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


@pytest.fixture
def family(conn) -> dict[str, int]:
    """I am Sergey Ivanov (photo 1); Anna Smith, my wife, is "Annie" (photo 2)."""
    for pid in PHOTOS:
        add_photo(
            conn,
            photo_id=pid,
            content_hash=f"h{pid}",
            thumb_key=f"{pid}.jpg",
            width=4000,
            height=3000,
            ai_title=f"caption {pid}",
            shot_at=f"2025-07-12T1{pid}:00:00",
        )
    people = {name: add_person(conn, name=name) for name in (ME, WIFE)}
    for pid, name in ((1, ME), (2, WIFE)):
        add_face(
            conn,
            photo_id=pid,
            group_id=add_face_group(conn, person_id=people[name]),
            vector=(1.0, 0.0),
        )
    set_relation(conn, OWNER, people[ME], Relation.ME)
    set_relation(conn, OWNER, people[WIFE], Relation.WIFE)
    set_nickname(conn, OWNER, people[WIFE], WIFE_NICKNAME)
    return people


def test_a_tribute_about_me_is_told_by_my_film_name_with_my_relations(conn, family, audio):
    group = store_tribute(
        conn,
        title="Sergey and the cake",
        description="Cake everywhere.",
        photo_ids=list(PHOTOS),
        person_id=family[ME],
        person_name=ME,
    )
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, group)

    prompt = told(models)
    assert result.decisions["story"]["teller"] == ME_FIRST
    assert result.decisions["story"]["teller_is_me"] is True
    assert f"{ME_FIRST} (me)" in photo_line(prompt, 1)
    assert f"{WIFE_NICKNAME} (my wife)" in photo_line(prompt, 2)
    assert not [p for p in models.story_prompts if "Ivanov" in p or "Smith" in p]


def test_a_shared_page_counts_a_nickname_as_a_name(conn):
    person = add_person(conn, name=FULL_NAME)
    assert not names_people(conn, OWNER, [f"{NICKNAME}: {LEGEND_TITLE}"])

    set_nickname(conn, OWNER, person, NICKNAME)

    assert names_people(conn, OWNER, [f"{NICKNAME}: {LEGEND_TITLE}"])
    assert names_people(conn, OWNER, [f"{NICKNAME}а позвали к столу."])
    assert names_people(conn, OWNER, [f"{FIRST_NAME} пришёл первым."])


def test_another_owners_nickname_is_not_a_name_here(conn):
    set_nickname(conn, 2, add_person(conn, owner_id=2, name=FULL_NAME), NICKNAME)

    assert not names_people(conn, OWNER, [f"{NICKNAME}: {LEGEND_TITLE}"])


def test_people_who_share_a_first_name_keep_their_own_relations(conn, audio):
    for pid in PHOTOS:
        add_photo(
            conn,
            photo_id=pid,
            content_hash=f"h{pid}",
            thumb_key=f"{pid}.jpg",
            width=4000,
            height=3000,
            ai_title=f"caption {pid}",
            shot_at=f"2025-07-12T1{pid}:00:00",
        )
    relations = {
        ME: Relation.ME,
        "Анна Иванова": Relation.WIFE,
        "Анна Смирнова": None,
        "Саша Петров": Relation.SON,
        "Саша Иванов": Relation.BROTHER,
    }
    faces = {ME: 1, "Анна Иванова": 1, "Анна Смирнова": 2, "Саша Петров": 3, "Саша Иванов": 3}
    people = {name: add_person(conn, name=name) for name in relations}
    for name, pid in faces.items():
        add_face(
            conn,
            photo_id=pid,
            group_id=add_face_group(conn, person_id=people[name]),
            vector=(1.0, 0.0),
        )
    for name, relation in relations.items():
        if relation is not None:
            set_relation(conn, OWNER, people[name], relation)
    group = store_tribute(
        conn,
        title="Sergey and the cake",
        description="Cake everywhere.",
        photo_ids=list(PHOTOS),
        person_id=people[ME],
        person_name=ME,
    )
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, group)

    prompt = told(models)
    assert "Анна (my wife)" in photo_line(prompt, 1)
    friend = photo_line(prompt, 2)
    assert "Анна" in friend and "Анна (" not in friend
    brothers = photo_line(prompt, 3)
    assert "Саша (my son)" in brothers and "Саша (my brother)" in brothers
