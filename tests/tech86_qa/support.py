"""TECH-86 QA: the fakes and builders the film tests share."""

import json
import re

from albums.memory_store import Memory, replace_memories
from feed.director import direct
from feed.signals import ShotSignal
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.test_feed_build import FakeModels

OWNER = 1
FULL_NAME = "Денис Петров"
FIRST_NAME = "Денис"
SURNAME = "Петров"
NICKNAME = "Дэн"

REWRITE_MARKS = ("PROBLEMS TO FIX", "ЧТО ИСПРАВИТЬ")
REVIEW_MARKS = ("REVIEW THE STORY", "ПРОВЕРЬ РАССКАЗ")
ONE_DAY_TELL_MARKS = ("WHAT THE DAY WAS", "ЧТО ЭТО ЗА ДЕНЬ")
SPAN_TELL_MARKS = ("WHAT THIS MEMORY IS", "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ")
TELL_MARKS = ONE_DAY_TELL_MARKS + SPAN_TELL_MARKS
EXPAND_MARKS = ("Допиши", "more sentences")
WEAVE_MARKS = ("ПРЕДЛОЖЕНИЕ", "SENTENCE:")
MATCH_MARKS = ("Which numbered photograph",)

CLEAN_PROSE = (
    "Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
    "Было очень холодно, но город казался невероятно красивым. "
    "Мы гуляли допоздна и вернулись домой совершенно счастливыми."
)
REPEATED_RUN = (
    "Мы снова собирались, и Денис был в центре внимания, рядом с кем-то, а рядом с кем-то."
)
BAD_PROSE = (
    "Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
    f"{REPEATED_RUN} "
    "Мы гуляли допоздна и вернулись домой совершенно счастливыми."
)
REWRITTEN_PROSE = (
    "Мы встретились на старой площади, когда уже темнело. "
    "Денис рассказывал истории, и все смеялись до слёз. "
    "Домой мы шли медленно, не желая, чтобы вечер кончался."
)
ONE_DAY_CLAIM = "В конце этого дня я понял: быть рядом с ним — значит жить в режиме праздника."
ONE_DAY_PROSE = (
    "Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
    "Было очень холодно, но город казался невероятно красивым. "
    f"{ONE_DAY_CLAIM}"
)

DRESS = json.dumps(
    {
        "script": [
            {"sentence": 1, "shot": 1, "voice": ""},
            {"sentence": 2, "shot": 2, "voice": ""},
            {"sentence": 3, "shot": 1, "voice": ""},
        ],
        "narration": "",
        "narrator": "",
        "cards": [],
        "music_prompt": "warm ambient drone",
    }
)
REVIEW_OK = json.dumps({"ok": True, "problems": []})


def stage(prompt: str, schema: dict | None) -> str:
    if any(mark in prompt for mark in REWRITE_MARKS):
        return "rewrite"
    if any(mark in prompt for mark in REVIEW_MARKS) or "ok" in (schema or {}).get("properties", {}):
        return "review"
    if prompt.startswith("Translate into"):
        return "translate"
    for name, marks in (
        ("tell", TELL_MARKS),
        ("expand", EXPAND_MARKS),
        ("weave", WEAVE_MARKS),
        ("match", MATCH_MARKS),
    ):
        if any(mark in prompt for mark in marks):
            return name
    return "dress"


class StoryClient:
    """Answers every call of `write_story`. `reviews` and `rewrites` are answered in turn,
    each a raw reply or an Exception to raise; the last one repeats."""

    def __init__(
        self,
        *,
        prose: str = CLEAN_PROSE,
        reviews: tuple = (REVIEW_OK,),
        rewrites: tuple = (json.dumps({"story": REWRITTEN_PROSE}),),
        extra: str = "",
    ) -> None:
        self.prose = prose
        self.reviews = list(reviews)
        self.rewrites = list(rewrites)
        self.extra = extra
        self.calls: list[dict] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt, json_schema)
        self.calls.append({"stage": which, "prompt": prompt})
        if which == "review":
            return _answer(self.reviews)
        if which == "rewrite":
            return _answer(self.rewrites)
        if which in ("tell", "translate"):
            return json.dumps({"story": self.prose})
        if which == "expand":
            return json.dumps({"story": self.extra})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return DRESS

    def staged(self, which: str) -> list[str]:
        return [call["prompt"] for call in self.calls if call["stage"] == which]


def _answer(replies: list) -> str:
    reply = replies.pop(0) if len(replies) > 1 else replies[0]
    if isinstance(reply, Exception):
        raise reply
    return reply


def sig(pid: int, shot_at: str | None = None) -> ShotSignal:
    return ShotSignal(
        photo_id=pid,
        width=4000,
        height=3000,
        shot_at=shot_at,
        caption=f"caption {pid}",
        description=f"a full description {pid}",
        place=None,
        tags={},
        scores={},
        vector=None,
    )


def edit_of(count: int):
    return direct([sig(pid) for pid in range(1, count + 1)])


class SpanModels(FakeModels):
    """`FakeModels` that also tells a story for the time-span prompt and records every
    prompt."""

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        if any(mark in prompt for mark in SPAN_TELL_MARKS):
            self.story_prompts.append(prompt)
            russian = "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ" in prompt
            return json.dumps({"story": self.PROSE_RU if russian else self.PROSE_EN})
        return super().text_complete(model, messages, json_schema=json_schema, **kw)


def told(models: FakeModels) -> str:
    return next(p for p in models.story_prompts if any(mark in p for mark in TELL_MARKS))


def photo_line(prompt: str, number: int) -> str:
    lines = [line for line in prompt.splitlines() if line.startswith(f"{number}. ")]
    assert len(lines) == 1, (number, prompt)
    return lines[0]


def add_memory(conn, shots: dict[int, str | None]) -> int:
    """A memory of the photos `shots` (photo id -> shot time), in that order."""
    for pid, shot_at in shots.items():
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
    replace_memories(conn, OWNER, [Memory("Beach day", "Warm afternoon.", list(shots), "sig")])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


def face_of(conn, photo_id: int, person_id: int) -> None:
    group = add_face_group(conn, person_id=person_id)
    add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))


def person_named(conn, name: str = FULL_NAME) -> int:
    return add_person(conn, name=name)


LISTED = re.compile(r"^(\d+)\. (.*)$")


def listed(prompt: str) -> list[str]:
    """The numbered photograph texts a matching prompt lists, in order."""
    return [found.group(2) for found in map(LISTED.match, prompt.splitlines()) if found]
