"""TECH-89: a tribute keeps its story (AC7), the review page offers every usable photo
(AC2), the suggested stories (AC3), the story leads the writing call (AC7) and the picker
offers a person who has a tribute (AC1) — design §6, §11."""

import json
import re
import threading

from albums.memory_store import Memory, add_tribute, read_memories, tribute_prompt
from albums.tribute import (
    compose_tribute,
    person_tribute_photos,
    suggest_tribute_prompts,
    tribute_candidates,
)
from feed.ideas import MAX_IDEA_CHARS
from ingest.people import get_person
from search.people import PersonPhotos
from tests.test_tribute_qa import (
    ANNA,
    BEN,
    CAKE_RU,
    CAKE_TEXT,
    CAKE_TITLE,
    LEGEND_TEXT,
    LEGEND_TITLE,
    MODEL,
    OWNER,
    SIGNATURE,
    TributeModel,
    add_person_photos,
    answer,
    store_tribute,
    stored_tributes,
)

STORY = "Her garden years: the hose, the roses and the summer she won every water fight."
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
_PICTURE = re.compile(r"\bpicture (\d+)\b")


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


# --- AC7: the story is stored with the tribute ------------------------------------------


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


# --- AC2: the review page offers every captioned main photo -----------------------------


def test_the_review_page_offers_every_captioned_main_photo_oldest_first(conn):
    # Ids run against time (id 30 is the oldest), so id order cannot pass. Photo 31 has no
    # caption and photo 32 is a near-duplicate member of photo 1: neither is offered.
    captioned = {photo_id: 100 - photo_id for photo_id in range(1, 31)}
    anna = add_person_photos(conn, ANNA, captioned | {31: 0, 32: 200}, uncaptioned=(31,))
    conn.execute("UPDATE photos SET duplicate_of = 1 WHERE id = 32")
    add_person_photos(conn, BEN, {41: 75, 42: 80})

    offered = person_tribute_photos(conn, OWNER, anna)

    assert offered == list(range(30, 0, -1))


# --- AC3: the suggested stories ---------------------------------------------------------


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


# --- AC1: the picker offers a person who already has a tribute --------------------------


def test_the_picker_offers_a_person_who_already_has_a_tribute(conn):
    anna = add_person_photos(conn, ANNA, {1: 0, 2: 1, 3: 2})
    ben = add_person_photos(conn, BEN, {11: 0, 12: 1})
    store_tribute(conn, title=LEGEND_TITLE, description=LEGEND_TEXT, photo_ids=[1, 2],
                  person_id=anna, person_name=ANNA)

    offered = tribute_candidates(conn, OWNER)

    assert offered == [PersonPhotos(id=anna, name=ANNA, photos=3),
                       PersonPhotos(id=ben, name=BEN, photos=2)]
