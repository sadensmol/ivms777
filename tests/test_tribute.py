"""Tributes (design §6, §11): which photos a tribute uses, how it is written, stored, retold,
reviewed and filmed."""

import json
import re
import threading
from collections.abc import Iterable
from datetime import date, timedelta
from itertools import pairwise

import pytest

from albums.memories_build import rebuild_memory
from albums.memory_store import (
    Memory,
    MemoryText,
    add_tribute,
    current_signature,
    memory_text,
    photo_ids_for_group,
    read_memories,
    replace_memories,
    stored_signature,
    tribute_prompt,
)
from albums.tribute import (
    MAX_TRIBUTE_PHOTOS,
    compose_tribute,
    person_tribute_photos,
    suggest_tribute_prompts,
    tribute_candidates,
    tribute_photos,
)
from feed.build import build_presentation
from feed.ideas import MAX_IDEA_CHARS, read_idea, set_idea
from feed.mood import HIGH, SAMPLING
from feed.notes import add_note, read_notes
from feed.store import Presentation, read_presentation, save_presentation
from feed.voice import offered
from ingest.people import (
    Relation,
    delete_person,
    get_person,
    me_person,
    set_nickname,
    set_relation,
)
from search.people import PersonPhotos
from storage.local import LocalStorage
from tests.factories import NOW, add_face, add_face_group, add_person, add_photo
from tests.test_feed_build import (
    FIRST_NAME,
    FULL_NAME,
    MAX,
    ME,
    ME_FIRST,
    ONE_DAY,
    PHOTOS,
    SURNAME,
    WIFE,
    WIFE_NICKNAME,
    FakeModels,
    PresetModels,
    SavedModels,
    _assert_told_by_me,
    _face,
    _photos_me,
    _voice_of,
    narrate_with,
    narrate_with_preset,
    person_named,
    photo_line,
    told,
    told_span,
)
from tests.test_feed_build import LEGEND_TEXT as HIS_LEGEND_TEXT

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


SERGEY = "Sergey"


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


BEACH = "Beach day"
BEACH_TEXT = "A warm afternoon by the water."
WOODS = "Woods walk"
WOODS_TEXT = "Rain all day in the woods."
OLD_TITLE = "An old telling"
OLD_TEXT = "Told before the new photos came."
NOTE = "That was her first bike."
STORY = "Her garden years: the hose, the roses and the summer she won every water fight."
IDEA = "A garden film, warm and silly."
_PICTURE = re.compile(r"\bpicture (\d+)\b")


def _photos(conn, photo_ids) -> None:
    for photo_id in photo_ids:
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the sea",
                  shot_at=f"2025-07-12T1{photo_id % 10}:00:00")


def _film(group_id: int) -> Presentation:
    return Presentation(group_id=group_id, language="en", signature=SIGNATURE,
                        timeline={"title": OLD_TITLE, "shots": [{"photo_id": 1}]},
                        music_key="aa/bb/aabb.wav", narration_key="cc/dd/ccdd.wav",
                        status="ready")


def _fts_ids(conn, term: str) -> set[int]:
    return {int(row[0]) for row in conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (term,))}


def test_adding_a_tribute_stores_it_beside_the_memories(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    _photos(conn, (11, 12))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE)])
    beach_id = conn.execute("SELECT id FROM groups WHERE name = ?", (BEACH,)).fetchone()["id"]
    tribute = Memory(CAKE_TITLE, CAKE_TEXT, [3, 1, 2], SIGNATURE, kind="tribute",
                     texts={"ru": CAKE_RU}, person_id=anna, person_name=ANNA)

    group_id = add_tribute(conn, OWNER, tribute)

    assert group_id > 0 and group_id != beach_id
    assert photo_ids_for_group(conn, group_id) == [3, 1, 2]
    assert stored_tributes(conn)[group_id]["person_id"] == anna
    stored = {memory.title: memory for memory in read_memories(conn, OWNER)}
    assert stored[CAKE_TITLE].kind == "tribute"
    assert (stored[CAKE_TITLE].person_id, stored[CAKE_TITLE].person_name) == (anna, ANNA)
    assert memory_text(conn, group_id, "ru") == CAKE_RU
    assert _fts_ids(conn, "candle") == {group_id}
    assert stored[BEACH].photo_ids == [11, 12]
    assert conn.execute("SELECT id FROM groups WHERE name = ?", (BEACH,)).fetchone()["id"] == beach_id


def test_rebuilding_the_memories_keeps_the_tribute_its_notes_and_its_films(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    _photos(conn, (11, 12, 13, 14))
    replace_memories(conn, OWNER, [Memory(BEACH, BEACH_TEXT, [11, 12], SIGNATURE)])
    group_id = store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[3, 1, 2],
                             person_id=anna, person_name=ANNA)
    add_note(conn, group_id, 4.0, NOTE)
    save_presentation(conn, _film(group_id))

    replace_memories(conn, OWNER, [Memory(WOODS, WOODS_TEXT, [13, 14], SIGNATURE)])

    assert list(stored_tributes(conn)) == [group_id]
    assert photo_ids_for_group(conn, group_id) == [3, 1, 2]
    assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
    assert read_presentation(conn, group_id, "en") is not None
    assert _fts_ids(conn, "candle") == {group_id}
    assert sorted(memory.title for memory in read_memories(conn, OWNER)) == [CAKE_TITLE, WOODS]


def test_a_tribute_does_not_make_unbuilt_memories_look_fresh(conn):
    # No memory was ever built, so the memories are stale. A tribute written against the
    # current library must not answer for them.
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    store_tribute(conn, title=CAKE_TITLE, description=CAKE_TEXT, photo_ids=[1, 2, 3],
                  person_id=anna, person_name=ANNA, signature=current_signature(conn, OWNER))

    assert stored_signature(conn, OWNER) != current_signature(conn, OWNER)


def test_retelling_a_tribute_keeps_its_photos_and_story_in_place(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    group_id = store_tribute(conn, title=OLD_TITLE, description=OLD_TEXT, photo_ids=[1, 2],
                             person_id=anna, person_name=ANNA)
    conn.execute("UPDATE groups SET params = json_set(params, '$.prompt', ?) WHERE id = ?",
                 (STORY, group_id))
    set_idea(conn, group_id, IDEA)
    add_note(conn, group_id, 4.0, NOTE)
    save_presentation(conn, _film(group_id))
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [2, 1])},
                         russian={CAKE_TITLE: CAKE_RU})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert set(_PICTURE.findall(model.writing_prompts[0])) == {"1", "2"}
    assert STORY in model.writing_prompts[0]
    assert photo_ids_for_group(conn, group_id) == [2, 1]
    row = conn.execute("SELECT name FROM groups WHERE id = ?", (group_id,)).fetchone()
    assert row["name"] == CAKE_TITLE
    params = stored_tributes(conn)[group_id]
    assert (params["person_id"], params["person_name"]) == (anna, ANNA)
    assert params.get("prompt") == STORY
    assert read_idea(conn, group_id) == IDEA
    assert [note.text for note in read_notes(conn, group_id)] == [NOTE]
    assert read_presentation(conn, group_id, "en") is None


def test_retelling_a_tribute_of_a_deleted_person_keeps_its_photos_and_name(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    group_id = store_tribute(conn, title=OLD_TITLE, description=OLD_TEXT, photo_ids=[1, 2],
                             person_id=anna, person_name=ANNA)
    delete_person(conn, OWNER, anna)
    model = TributeModel({ANNA: answer(LEGEND_TITLE, LEGEND_TEXT, [2, 1])})

    retold = rebuild_memory(conn, model, MODEL, OWNER, group_id)

    assert retold is not None
    assert ANNA in model.writing_prompts[0]
    assert sorted(photo_ids_for_group(conn, group_id)) == [1, 2]
    name = conn.execute("SELECT name FROM groups WHERE id = ?", (group_id,)).fetchone()["name"]
    assert ANNA in name
    assert stored_tributes(conn)[group_id]["person_name"] == ANNA


STORIES = (
    "The summer of the garden hose, when nobody stayed dry.",
    "Roses, mud and a very proud gardener.",
    "Every party ends with her laughing the loudest.",
)

RU_STORY = 'Её «садовые годы»: шланг, розы и "лето, когда все промокли" & смех.'
RU_STORIES = (
    "Лето садового шланга, когда никто не остался сухим.",
    "Розы, грязь и очень гордая садовница.",
    "Каждый праздник кончается её смехом.",
)


class StoryModel:
    """The inference client as the suggestion call sees it: each call is recorded and
    answered with the next of `replies` (the last one repeats); a reply is a dict, a string
    or an exception. With `hold_first`, the first call waits for `release`."""

    def __init__(self, *replies: object, hold_first: bool = False) -> None:
        self.replies = list(replies)
        self.hold_first = hold_first
        self.prompts: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.answered = 0

    def complete(self, model, messages, **_kwargs) -> str:
        self.prompts.append("\n".join(str(message.get("content", "")) for message in messages))
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if self.hold_first and len(self.prompts) == 1:
            self.entered.set()
            self.release.wait(timeout=10)
        self.answered += 1
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def stories(*texts: str) -> dict:
    """A usable suggestion answer, in the keys PLAN.md S2 names."""
    return {"action": "answer", "prompts": list(texts)}


def listed_photos(prompt: str) -> set[int]:
    """The photo ids a model call lists, read from the captions `add_person_photos` gives."""
    return {int(found) for found in _PICTURE.findall(prompt)}


def test_a_tributes_story_is_stored_and_read_back(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    tribute = Memory(CAKE_TITLE, CAKE_TEXT, [3, 1, 2], SIGNATURE, kind="tribute",
                     texts={"ru": CAKE_RU}, person_id=anna, person_name=ANNA, prompt=STORY)

    group_id = add_tribute(conn, OWNER, tribute)

    assert stored_tributes(conn)[group_id].get("prompt") == STORY
    assert tribute_prompt(conn, group_id) == STORY
    stored = {memory.title: memory for memory in read_memories(conn, OWNER)}
    assert stored[CAKE_TITLE].prompt == STORY


def test_the_story_leads_the_writing_call_and_is_kept_with_the_tribute(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2, 4: 3})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [3, 1, 4, 2])},
                         russian={CAKE_TITLE: CAKE_RU})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3, 4], signature=SIGNATURE, prompt=STORY)

    assert tribute is not None
    assert STORY in model.writing_prompts[0]
    assert tribute.prompt == STORY


def test_a_russian_story_with_quotes_reaches_the_writing_call_as_written(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = TributeModel({ANNA: answer(CAKE_TITLE, CAKE_TEXT, [1, 2, 3])},
                         russian={CAKE_TITLE: CAKE_RU})

    tribute = compose_tribute(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                              [1, 2, 3], signature=SIGNATURE, prompt=RU_STORY)

    assert tribute is not None
    assert RU_STORY in model.writing_prompts[0]
    assert tribute.prompt == RU_STORY


def test_the_review_page_offers_every_captioned_main_photo_oldest_first(conn):
    # Ids run against time (id 30 is the oldest), so id order cannot pass. Photo 31 has no
    # caption and photo 32 is a near-duplicate member of photo 1: neither is offered.
    captioned = {photo_id: 100 - photo_id for photo_id in range(1, 31)}
    anna = add_person_photos(conn, ANNA, captioned | {31: 0, 32: 200}, uncaptioned=(31,))
    conn.execute("UPDATE photos SET duplicate_of = 1 WHERE id = 32")
    add_person_photos(conn, BEN, {41: 75, 42: 80})

    offered = person_tribute_photos(conn, OWNER, anna)

    assert offered == list(range(30, 0, -1))


def test_three_stories_are_suggested_by_one_call_about_exactly_the_chosen_photos(conn):
    anna = add_person_photos(conn, ANNA, {photo_id: photo_id for photo_id in range(1, 7)})
    model = StoryModel(stories(*STORIES))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [2, 4, 5], language="en")

    assert suggested == list(STORIES)
    assert len(model.prompts) == 1
    assert listed_photos(model.prompts[0]) == {2, 4, 5}
    assert ANNA in model.prompts[0]


def test_stories_are_asked_for_in_russian_when_the_ui_is_russian(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*RU_STORIES))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [1, 2, 3], language="ru")

    assert suggested == list(RU_STORIES)
    assert len(model.prompts) == 1
    assert "russian" in model.prompts[0].casefold()


def test_suggestions_are_at_most_three_distinct_trimmed_stories_within_the_idea_cap(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories("  The   hose\n war  ", "The hose war", "", "   ", "Roses",
                               "x" * (MAX_IDEA_CHARS + 200), "Fourth", "Fifth"))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [1, 2, 3], language="en")

    assert len(suggested) == 3
    assert suggested[:2] == ["The hose war", "Roses"]
    assert len(set(suggested)) == 3
    assert all(0 < len(text) <= MAX_IDEA_CHARS and text == " ".join(text.split())
               for text in suggested)


DENIS_STORY = ("Denis, the adventurous spirit, can tell the tale of those unforgettable rainy "
               "days spent exploring the woods with friends.")
UNLABELLED_STORY = "Her story one summer: the hose won."


@pytest.mark.parametrize(
    ("replies", "expected"),
    [
        pytest.param((f"Story one: {DENIS_STORY}", f"Story two: {STORIES[1]}",
                      f"Story three: {STORIES[2]}"),
                     [DENIS_STORY, STORIES[1], STORIES[2]], id="english-ordinal"),
        pytest.param((f"Story 2 - {STORIES[0]}", f"story 3. {STORIES[1]}",
                      f"STORY ONE — {STORIES[2]}"),
                     list(STORIES), id="numbered-and-dashed"),
        pytest.param((f"История первая: {RU_STORIES[0]}", f"история 2 – {RU_STORIES[1]}",
                      RU_STORIES[2]),
                     list(RU_STORIES), id="russian"),
        pytest.param((STORIES[0], f"Story two: {STORIES[1]}", UNLABELLED_STORY),
                     [STORIES[0], STORIES[1], UNLABELLED_STORY], id="unlabelled-kept-whole"),
        pytest.param((f"Story one: {STORIES[0]}", STORIES[0], f"Story three: {STORIES[2]}"),
                     [STORIES[0], STORIES[2]], id="label-hid-a-duplicate"),
        pytest.param((f"Story one: {'x' * MAX_IDEA_CHARS}",),
                     ["x" * MAX_IDEA_CHARS], id="cap-counts-the-story-without-its-label"),
    ],
)
def test_a_suggested_story_loses_the_label_the_model_put_before_it(conn, replies, expected):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(*replies))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [1, 2, 3], language="en")

    assert suggested == expected


@pytest.mark.parametrize(
    "opening",
    [
        pytest.param("История из-за дождя закончилась в луже.", id="russian-hyphenated-word"),
        pytest.param("История любви. Он встретил её на танцах.", id="russian-word-and-full-stop"),
        pytest.param("Story well-known in town: Anna rules the garden.", id="english-hyphenated"),
        pytest.param("Story time: Anna reads to the whole street.", id="english-word-and-colon"),
        pytest.param("Story 2-time winner Anna takes the cake.", id="number-joined-by-hyphen"),
    ],
)
def test_a_suggested_story_that_opens_with_story_and_a_word_stays_whole(conn, opening):
    # Regression (review rv1): the label strip cut real story openings that start with "Story".
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories(opening, STORIES[1], STORIES[2]))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [1, 2, 3], language="en")

    assert suggested == [opening, STORIES[1], STORIES[2]]


def test_a_suggestion_that_is_only_a_label_is_no_story(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    model = StoryModel(stories("Story one:", "История вторая —", STORIES[0]))

    suggested = suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                                        [1, 2, 3], language="en")

    assert suggested == [STORIES[0]]


@pytest.mark.parametrize("relation", [pytest.param(None, id="someone"),
                                      pytest.param(Relation.ME, id="me")])
def test_the_suggestion_call_shows_the_model_no_ordinal_story_label(conn, relation):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    if relation is not None:
        set_relation(conn, OWNER, anna, relation)
    model = StoryModel(stories(*STORIES))

    suggest_tribute_prompts(conn, model, MODEL, OWNER, get_person(conn, OWNER, anna),
                            [1, 2, 3], language="en")

    assert len(model.prompts) == 1
    assert not re.search(r"\bstory (one|two|three)\b", model.prompts[0], re.IGNORECASE)


def test_the_picker_offers_a_person_who_already_has_a_tribute(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    ben = add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    offered = tribute_candidates(conn, OWNER)

    assert offered == [PersonPhotos(id=anna, name=ANNA, photos=3),
                       PersonPhotos(id=ben, name=BEN, photos=2)]


PERSON = "Anna"
PERSON_ID = 7
TITLE = "A big day out"
DESCRIPTION = "Cake, candles and a garden full of people."
RUSSIAN_TRIBUTE_WORDS = ("посвящ", "смешн", "весёл", "весел", "шутл", "забавн", "юмор",
                         "поздрав")


@pytest.fixture
def tribute(conn):
    for pid in (1, 2, 3):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  width=4000, height=3000, ai_title=f"caption {pid}",
                  shot_at=f"2025-07-12T1{pid}:00:00")
    return store_tribute(conn, title=TITLE, description=DESCRIPTION, photo_ids=[1, 2, 3],
                         person_id=PERSON_ID, person_name=PERSON)


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def _tag_every_photo(conn, dimension: str, label: str) -> None:
    tag_id = conn.execute("INSERT INTO tags(dimension, label) VALUES (?, ?)",
                          (dimension, label)).lastrowid
    conn.executemany("INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'test')",
                     [(pid, tag_id) for pid in (1, 2, 3)])


def test_a_tribute_film_is_high_energy_and_told_as_a_tribute(conn, tribute, audio):
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, tribute)

    assert result.decisions["score"]["energy"] == HIGH
    assert models.scores[0]["guidance"] == SAMPLING[HIGH]["guidance"]
    assert models.scores[0]["temperature"] == SAMPLING[HIGH]["temperature"]
    prompt = told(models)
    assert PERSON in prompt
    assert "tribute" in prompt.casefold()


def test_a_tribute_film_of_sombre_photos_is_still_high_energy(conn, tribute, audio):
    _tag_every_photo(conn, "vibe", "melancholy")
    _tag_every_photo(conn, "emotion", "sad")

    result = build_presentation(conn, FakeModels(), audio, OWNER, tribute)

    assert result.decisions["score"]["energy"] == HIGH


def test_a_russian_tribute_film_is_told_as_a_tribute_in_russian(conn, tribute, audio):
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, tribute, language="ru")

    prompt = told(models)
    assert PERSON in prompt
    assert any(word in prompt.casefold() for word in RUSSIAN_TRIBUTE_WORDS)


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_calm_tribute_film_is_read_by_a_bright_narrator(conn, tribute, audio, language):
    # No narrator is cast, so the mood picks one (§11.1); calm photos must not pick it.
    _tag_every_photo(conn, "vibe", "calm")
    bright = {speaker.name for speaker in offered(language) if speaker.register == "bright"}

    result = build_presentation(conn, FakeModels(), audio, OWNER, tribute, language=language)

    assert result.decisions["cast"]["narrator_chosen_by"] == "mood"
    assert result.decisions["cast"]["narrator_used"] in bright


def test_a_tribute_film_is_told_to_the_first_name(conn, audio):
    for pid, shot_at in ONE_DAY.items():
        add_photo(
            conn,
            photo_id=pid,
            content_hash=f"h{pid}",
            thumb_key=f"{pid}.jpg",
            width=4000,
            height=3000,
            ai_title=f"caption {pid}",
            shot_at=shot_at,
        )
    person = person_named(conn)
    group = store_tribute(
        conn,
        title="A big day out",
        description="Cake and candles.",
        photo_ids=list(ONE_DAY),
        person_id=person,
        person_name=FULL_NAME,
    )
    models = FakeModels()

    build_presentation(conn, models, audio, OWNER, group)

    prompt = told(models)
    assert SURNAME not in prompt
    assert FIRST_NAME in prompt


def test_a_tribute_is_written_to_the_first_name(conn):
    person = add_person_photos(conn, FULL_NAME, {1: 0, 2: 1, 3: 2})
    model = TributeModel({FIRST_NAME: answer(LEGEND_TITLE, HIS_LEGEND_TEXT, [1, 2, 3])})

    compose_tribute(
        conn, model, "planner", OWNER, get_person(conn, OWNER, person), [1, 2, 3], signature="sig"
    )

    prompt = model.writing_prompts[0]
    assert SURNAME not in prompt
    assert FIRST_NAME in prompt


def test_a_tribute_title_without_the_name_gets_the_first_name(conn):
    person = add_person_photos(conn, FULL_NAME, {1: 0, 2: 1, 3: 2})
    model = TributeModel({FIRST_NAME: answer(LEGEND_TITLE, HIS_LEGEND_TEXT, [1, 2, 3])})

    tribute = compose_tribute(
        conn, model, "planner", OWNER, get_person(conn, OWNER, person), [1, 2, 3], signature="sig"
    )

    assert tribute is not None
    assert SURNAME not in tribute.title
    assert tribute.title.startswith(FIRST_NAME)
    assert LEGEND_TITLE in tribute.title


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

    prompt = told_span(models)
    assert result.decisions["story"]["teller"] == ME_FIRST
    assert result.decisions["story"]["teller_is_me"] is True
    assert f"{ME_FIRST} (me)" in photo_line(prompt, 1)
    assert f"{WIFE_NICKNAME} (my wife)" in photo_line(prompt, 2)
    assert not [p for p in models.story_prompts if "Ivanov" in p or "Smith" in p]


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

    prompt = told_span(models)
    assert "Анна (my wife)" in photo_line(prompt, 1)
    friend = photo_line(prompt, 2)
    assert "Анна" in friend and "Анна (" not in friend
    brothers = photo_line(prompt, 3)
    assert "Саша (my son)" in brothers and "Саша (my brother)" in brothers


@pytest.fixture
def me_family(conn) -> dict[str, int]:
    """Sergey is me, Anna is my wife, Max has no relation. Sergey is on photo 1, Anna and
    Max on photo 2, nobody on photo 3."""
    _photos_me(conn)
    people = {name: add_person(conn, name=name) for name in (SERGEY, ANNA, MAX)}
    _face(conn, 1, people[SERGEY])
    _face(conn, 2, people[ANNA])
    _face(conn, 2, people[MAX])
    set_relation(conn, OWNER, people[SERGEY], Relation.ME)
    set_relation(conn, OWNER, people[ANNA], Relation.WIFE)
    return people


@pytest.fixture
def voices(tmp_path):
    return LocalStorage(tmp_path / "voices")


@pytest.fixture
def tribute_about_me(conn, me_family):
    return store_tribute(conn, title="Sergey and the cake", description="Cake everywhere.",
                         photo_ids=list(PHOTOS), person_id=me_family[SERGEY], person_name=SERGEY)


def test_an_automatic_film_of_a_tribute_about_me_is_told_by_me(conn, tribute_about_me, audio):
    models = FakeModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH
    assert "tribute" in told(models).casefold()


def test_a_preset_film_of_a_tribute_about_me_is_told_by_me(conn, tribute_about_me, audio):
    narrate_with_preset(conn, tribute_about_me, "af_bella")
    models = PresetModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH


def test_a_film_of_a_tribute_about_me_in_my_wifes_voice_is_still_told_by_me(
        conn, me_family, tribute_about_me, audio, voices):
    narrate_with(conn, tribute_about_me, _voice_of(conn, voices, me_family[ANNA]))
    models = SavedModels()

    result = build_presentation(conn, models, audio, OWNER, tribute_about_me, voices=voices)

    _assert_told_by_me(result, models, me="me", wife="my wife")
    assert result.decisions["score"]["energy"] == HIGH
