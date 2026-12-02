"""TECH-67: a tribute picks the person's captioned photos (AC5) and is written as a funny,
birthday-style story about them by name (AC6, AC3 cancel) — design §11."""

import json
import threading
from collections.abc import Iterable
from datetime import date, timedelta
from itertools import pairwise

from albums.memory_store import MemoryText
from albums.tribute import MAX_TRIBUTE_PHOTOS, compose_tribute, tribute_photos
from ingest.people import get_person
from tests.factories import NOW, add_face, add_face_group, add_person, add_photo

OWNER = 1
MODEL = "planner"
SIGNATURE = "sig"
ANNA = "Anna"
BEN = "Ben"
FIRST_DAY = date(2020, 1, 1)

CAKE_TITLE = "Anna, Queen of the Cake"
CAKE_TEXT = "She blew out every candle and then the dog ate the rest."
CAKE_RU = MemoryText(title="Анна, королева торта", description="Она задула все свечи.")
LEGEND_TITLE = "The Legend of the Garden Hose"
LEGEND_TEXT = "Nobody stayed dry, and she laughed the loudest."


class TributeModel:
    """The inference client as a tribute sees it. A call that carries one of the scripted
    English titles is the Russian text call; any other call that names a scripted person is
    the writing call. `answers[name]` and `russian[title]` are a reply or an exception.
    The writing call for `hold_for` waits for `release`, so a test can act mid-job."""

    def __init__(self, answers: dict[str, object], *, russian: dict[str, object] | None = None,
                 hold_for: str | None = None) -> None:
        self.answers = answers
        self.russian = russian or {}
        self.hold_for = hold_for
        self.entered = threading.Event()
        self.release = threading.Event()
        self.writing_prompts: list[str] = []
        self.text_prompts: list[str] = []

    def complete(self, model, messages, **_kwargs) -> str:
        prompt = "\n".join(str(message.get("content", "")) for message in messages)
        for title, reply in self.russian.items():
            if title in prompt:
                self.text_prompts.append(prompt)
                return _reply(reply)
        for name, reply in self.answers.items():
            if name in prompt:
                self.writing_prompts.append(prompt)
                if name == self.hold_for:
                    self.entered.set()
                    self.release.wait(timeout=10)
                return _reply(reply)
        return json.dumps({"action": "answer", "keep": False})


def _reply(reply: object) -> str:
    if isinstance(reply, Exception):
        raise reply
    if isinstance(reply, MemoryText):
        return json.dumps({"title": reply.title, "description": reply.description},
                          ensure_ascii=False)
    return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def answer(title: str, description: str, order: Iterable[int]) -> dict:
    """A usable writing answer, in the keys of the memory agent's answer (§11)."""
    return {"action": "answer", "keep": True, "title": title, "description": description,
            "order": list(order), "drop_photo_ids": []}


def shot(day: int) -> str:
    return f"{(FIRST_DAY + timedelta(days=day)).isoformat()}T10:00:00"


def add_person_photos(conn, name: str, days: dict[int, int], *,
                      uncaptioned: Iterable[int] = ()) -> int:
    """A person with a face on each photo of `days` (photo id -> day of its shot)."""
    person = add_person(conn, name=name)
    group = add_face_group(conn, person_id=person)
    plain = set(uncaptioned)
    for photo_id, day in days.items():
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
                  caption=None if photo_id in plain else f"a garden party, picture {photo_id}",
                  shot_at=shot(day), width=4000, height=3000, ai_title=f"caption {photo_id}")
        add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))
    return person


def store_tribute(conn, *, title: str, description: str, photo_ids: list[int],
                  person_id: int, person_name: str, signature: str = SIGNATURE) -> int:
    """A stored tribute as the plan stores one (D2): a memory row whose params carry the
    kind `tribute` and the person."""
    params = {"signature": signature, "kind": "tribute", "person_id": person_id,
              "person_name": person_name}
    group_id = int(conn.execute(
        "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
        " VALUES (?, 'memory', ?, ?, ?, 'accepted', ?)",
        (OWNER, title, description, json.dumps(params), NOW),
    ).lastrowid)
    conn.execute("INSERT INTO memory_fts(rowid, name, description) VALUES (?, ?, ?)",
                 (group_id, title, description))
    conn.executemany("INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
                     [(group_id, photo_id, rank) for rank, photo_id in enumerate(photo_ids)])
    return group_id


def stored_tributes(conn) -> dict[int, dict]:
    """group id -> params, for every stored memory of kind `tribute`."""
    found: dict[int, dict] = {}
    for row in conn.execute("SELECT id, params FROM groups WHERE owner_id = ? AND kind = 'memory'",
                            (OWNER,)):
        params = json.loads(row["params"] or "{}")
        if params.get("kind") == "tribute":
            found[int(row["id"])] = params
    return found


def _time_ordered(conn, photo_ids: Iterable[int]) -> list[int]:
    ids = list(photo_ids)
    marks = ",".join("?" * len(ids))
    return [int(row["id"]) for row in conn.execute(
        f"SELECT id FROM photos WHERE id IN ({marks}) ORDER BY shot_at, id", ids)]


# --- AC5: which photos a tribute uses ---------------------------------------------------


def test_a_tribute_uses_24_of_the_persons_captioned_photos_from_oldest_to_newest(conn):
    # Photo ids run against time (id 30 is the oldest), and the uncaptioned photos are the
    # very oldest and newest of Anna, so neither id order nor "all photos" can pass.
    captioned = {photo_id: 100 - photo_id for photo_id in range(1, 31)}
    uncaptioned = {31: 0, 32: 50, 33: 200}
    anna = add_person_photos(conn, ANNA, captioned | uncaptioned, uncaptioned=uncaptioned)
    add_person_photos(conn, BEN, {41: 75, 42: 80, 43: 85})

    chosen = tribute_photos(conn, OWNER, anna)

    assert len(chosen) == MAX_TRIBUTE_PHOTOS == 24
    assert len(set(chosen)) == len(chosen)
    assert set(chosen) <= set(captioned)
    oldest, newest = 30, 1
    assert oldest in chosen and newest in chosen
    assert chosen == _time_ordered(conn, chosen)


def test_a_person_with_few_photos_gets_every_captioned_one_once(conn):
    days = {1: 5, 2: 1, 3: 4, 4: 2, 5: 3, 6: 0}
    anna = add_person_photos(conn, ANNA, days, uncaptioned=(6,))
    # A second face of Anna on photo 3 must not count the photo twice.
    add_face(conn, photo_id=3, group_id=add_face_group(conn, person_id=anna), vector=(0.0, 1.0))

    assert tribute_photos(conn, OWNER, anna) == [2, 4, 5, 3, 1]


def test_the_24_photos_are_spread_evenly_over_the_persons_time(conn):
    anna = add_person_photos(conn, ANNA, {photo_id: photo_id for photo_id in range(1, 101)})

    chosen = tribute_photos(conn, OWNER, anna)

    assert len(chosen) == 24
    positions = [photo_id - 1 for photo_id in chosen]
    assert positions[0] == 0 and positions[-1] == 99
    # 99 steps over 23 gaps: an even spread steps 4 or 5 photos every time.
    gaps = [later - earlier for earlier, later in pairwise(positions)]
    assert set(gaps) <= {4, 5}, gaps


# --- AC6: the writing call and what it returns ------------------------------------------


def test_a_tribute_is_a_funny_birthday_story_about_the_person_by_name(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 1, 4, 2])},
                         russian={CAKE_TITLE: CAKE_RU})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3, 4], signature=SIGNATURE)

    assert tribute is not None
    prompt = model.writing_prompts[0].casefold()
    assert ANNA.casefold() in prompt
    assert "funny" in prompt and "birthday" in prompt
    assert tribute.title == CAKE_TITLE
    assert tribute.description == CAKE_TEXT
    assert tribute.photo_ids == [3, 1, 4, 2]
    assert tribute.kind == "tribute"
    assert (tribute.person_id, tribute.person_name) == (anna, ANNA)
    assert tribute.texts.get("ru") == CAKE_RU


def test_a_title_without_the_persons_name_gets_the_name(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [1, 2, 3])})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3], signature=SIGNATURE)

    assert tribute is not None
    assert ANNA in tribute.title
    assert LEGEND_TITLE in tribute.title


def test_a_failed_russian_call_keeps_the_tribute_in_english(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3])},
                         russian={CAKE_TITLE: RuntimeError("500 Internal Server Error")})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3], signature=SIGNATURE)

    assert tribute is not None
    assert tribute.title == CAKE_TITLE
    assert "ru" not in tribute.texts


# --- AC3: Cancel stops the job between the model calls ----------------------------------


def test_a_cancel_after_the_writing_call_stops_before_the_russian_call(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3])},
                         russian={CAKE_TITLE: CAKE_RU})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3], signature=SIGNATURE,
                              cancelled=lambda: len(model.writing_prompts) >= 1)

    assert len(model.writing_prompts) == 1
    assert model.text_prompts == []
    assert tribute is None
