"""TECH-80 — the telling prompt is cut to fit the text server's context (design §11.1).

The fake records every prompt and tells the story calls apart by the stage markers the
other story tests use. Token counts are re-derived here from the plan's rule: the
character estimate is `int(len / 3)`, and the telling call's answer room is 2000 tokens
plus 256 for the chat template."""

import json
import logging
import math
import re

import httpx
import pytest

from feed.director import direct
from feed.signals import ShotSignal
from feed.story import write_story

# The one-day tell, and the tell of a film whose photographs are undated or over several days.
TELL_MARKS = ("ЧТО ЭТО ЗА ДЕНЬ", "WHAT THE DAY WAS", "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ", "WHAT THIS MEMORY IS")
# The story check reads the story before it is cut (§11.1); its answer is not asked for here.
REVIEW_MARKS = ("REVIEW THE STORY", "ПРОВЕРЬ РАССКАЗ")
EXPAND_MARKS = ("Допиши", "more sentences")
WEAVE_MARKS = ("ПРЕДЛОЖЕНИЕ", "SENTENCE:")
MATCH_MARKS = ("Which numbered photograph",)

CONTEXT = 4096
SMALL_CONTEXT = 2048
ANSWER_ROOM = 2000 + 256
CHARS_PER_TOKEN = 3
CLIP = "…"
FLOOR_CHARS = 70

PROSE = ("Мы собрались у бабушки рано утром и долго накрывали большой стол. "
         "Она смеялась над каждым тостом и вспоминала, как танцевала в молодости. "
         "Вечером мы пели её любимые песни и разошлись совершенно счастливыми.")
DRESSED = {
    "script": [{"sentence": 1, "shot": 1, "voice": ""},
               {"sentence": 2, "shot": 2, "voice": ""},
               {"sentence": 3, "shot": 3, "voice": ""}],
    "narration": "",
    "narrator": "xenia",
    "cards": [],
    "music_prompt": "warm ambient drone",
}

TITLE = "Восемьдесят лет бабушке Нине"
DESCRIPTION = "Семейный праздник на даче, торт со свечами и песни до ночи."
SHORT_IDEA = "Смешной тост для бабушки Нины, с добрыми шутками."
PHOTOS = [
    "Бабушка задувает свечи на большом торте",
    "Внуки держат самодельный плакат с цифрой восемьдесят",
    "Вся семья поёт за длинным столом в саду",
]
NOTES = "[at 1] Бабушка сказала, что ей снова восемнадцать.\n"
IDEA_FILLER = ("Сегодня бабушке исполняется восемьдесят лет, и вся семья собралась за "
               "большим столом, чтобы вспомнить её смешные истории. ")
LONG_IDEA = "ЗАМЫСЕЛ-НАЧАЛО: " + IDEA_FILLER * (12_000 // len(IDEA_FILLER) + 1)
LONG_DESCRIPTION = "ОПИСАНИЕ-НАЧАЛО: " + IDEA_FILLER * 25
LONG_PHOTO = "ФОТО-НАЧАЛО: " + IDEA_FILLER * 25
LONG_TITLE = "Юбилей бабушки Нины: " + "дача, торт, песни и смех до самой ночи; " * 5
LONG_NOTES = "".join(
    f"[at {i}] Бабушка рассказала длинную историю о том, как она в молодости "
    f"работала на заводе и танцевала по субботам в городском парке.\n"
    for i in range(1, 13)
)
TRUNCATED_ANSWERS = {
    "bare": '{"story": "Жили-были бабушка и дедушка, и однажды',
    "fenced": '```json\n{"story": "Жили-были бабушка и дедушка, и однажды',
}


def stage(prompt: str) -> str:
    if prompt.startswith("Translate into"):
        return "translate"
    if any(mark in prompt for mark in REVIEW_MARKS):
        return "review"
    for name, marks in (("tell", TELL_MARKS), ("expand", EXPAND_MARKS),
                        ("weave", WEAVE_MARKS), ("match", MATCH_MARKS)):
        if any(mark in prompt for mark in marks):
            return name
    return "dress"


class FakeClient:
    """Answers every stage with a fixed reply and records each prompt. It has no token
    count, as a backend with no `/tokenize`."""

    def __init__(self, tell_answer: str | None = None) -> None:
        self.tell_answer = tell_answer or json.dumps({"story": PROSE})
        self.calls: list[tuple[str, str]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt))
        if which == "tell":
            return self.tell_answer
        if which == "translate":
            return json.dumps({"story": PROSE})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return json.dumps(DRESSED)

    def prompts_of(self, which: str) -> list[str]:
        return [prompt for name, prompt in self.calls if name == which]

    def tell_prompt(self) -> str:
        found = self.prompts_of("tell")
        assert found, f"no tell call was made: {[name for name, _ in self.calls]}"
        return found[0]


class DoubleCountingClient(FakeClient):
    """A server whose tokenizer counts twice the character estimate."""

    def text_tokens(self, text: str) -> int:
        return 2 * len(text) // CHARS_PER_TOKEN


class SilentCountingClient(FakeClient):
    def text_tokens(self, text: str) -> int | None:
        return None


class FailingCountingClient(FakeClient):
    def text_tokens(self, text: str) -> int | None:
        raise httpx.ConnectError("models service is down")


def sig(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT = direct([sig(1), sig(2), sig(3)])


def tell(client: FakeClient, *, context_tokens: int | None, title: str = TITLE,
         description: str = DESCRIPTION, idea: str = SHORT_IDEA,
         photos: list[str] | None = None, notes: str = NOTES):
    return write_story(client, "gemma", title=title, description=description, edit=EDIT,
                       language="ru", photos=photos or PHOTOS, notes=notes, idea=idea,
                       context_tokens=context_tokens)


def estimated_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def kept_prefix(prompt: str, text: str) -> tuple[int, str]:
    """How many of `text`'s first characters the prompt carries where `text` starts, and
    the character that follows them in the prompt."""
    start = prompt.find(text[:30])
    assert start != -1, f"the text is missing from the prompt: {text[:30]!r}"
    kept = 0
    while (kept < len(text) and start + kept < len(prompt)
           and prompt[start + kept] == text[kept]):
        kept += 1
    return kept, prompt[start + kept : start + kept + 1]


def assert_clipped(prompt: str, text: str) -> None:
    kept, after = kept_prefix(prompt, text)
    assert kept < len(text), f"the text was not cut: {text[:30]!r}"
    assert kept >= FLOOR_CHARS, f"only {kept} characters of {text[:30]!r} were kept"
    assert after == CLIP, f"the cut text ends with {after!r}, not {CLIP!r}"


def assert_whole(prompt: str, text: str) -> None:
    assert text in prompt, f"the text was cut: {text[:30]!r}"


def error_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records
            if record.name == "feed.story" and record.levelno >= logging.ERROR]


# --- AC2: a long idea fits ---------------------------------------------------------------


def test_a_long_russian_idea_gives_a_telling_prompt_that_fits_the_context():
    client = FakeClient()

    tell(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT


def test_a_long_idea_with_long_notes_still_fits_by_cutting_the_idea():
    client = FakeClient()

    tell(client, context_tokens=CONTEXT, idea=LONG_IDEA, notes=LONG_NOTES)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert_whole(prompt, LONG_NOTES.strip())


# --- AC3: nothing is cut when it fits ------------------------------------------------------


def test_a_memory_that_fits_is_told_whole_while_an_overflowing_idea_is_cut():
    fits = FakeClient()
    overflows = FakeClient()

    tell(fits, context_tokens=CONTEXT)
    tell(overflows, context_tokens=CONTEXT, idea=LONG_IDEA)

    told = fits.tell_prompt()
    for text in (TITLE, DESCRIPTION, SHORT_IDEA, NOTES.strip(), *PHOTOS):
        assert_whole(told, text)
    for number, text in enumerate(PHOTOS, 1):
        assert f"{number}. {text}" in told
    assert_clipped(overflows.tell_prompt(), LONG_IDEA)


def test_an_unknown_context_never_cuts_the_idea_a_known_one_does():
    unknown = FakeClient()
    known = FakeClient()

    tell(unknown, context_tokens=None, idea=LONG_IDEA)
    tell(known, context_tokens=CONTEXT, idea=LONG_IDEA)

    assert_whole(unknown.tell_prompt(), LONG_IDEA)
    assert_clipped(known.tell_prompt(), LONG_IDEA)


# --- AC4: the cut shortens long text first ------------------------------------------------


def test_the_cut_clips_the_long_idea_and_keeps_short_texts_title_and_notes_whole():
    client = FakeClient()

    tell(client, context_tokens=CONTEXT, title=LONG_TITLE, idea=LONG_IDEA,
         notes=LONG_NOTES)

    prompt = client.tell_prompt()
    assert_clipped(prompt, LONG_IDEA)
    assert prompt[prompt.find(LONG_IDEA[:30]):].startswith("ЗАМЫСЕЛ-НАЧАЛО:")
    assert_whole(prompt, LONG_TITLE)
    assert_whole(prompt, DESCRIPTION)
    assert_whole(prompt, LONG_NOTES.strip())
    for number, text in enumerate(PHOTOS, 1):
        assert f"{number}. {text}" in prompt


def test_the_cut_clips_every_long_text_and_keeps_every_photograph_line():
    client = FakeClient()
    photos = [PHOTOS[0], LONG_PHOTO, PHOTOS[2]]

    tell(client, context_tokens=CONTEXT, description=LONG_DESCRIPTION, idea=LONG_IDEA,
         photos=photos)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert_clipped(prompt, LONG_IDEA)
    assert_clipped(prompt, LONG_DESCRIPTION)
    assert_clipped(prompt, LONG_PHOTO)
    assert f"1. {PHOTOS[0]}" in prompt
    assert f"2. {LONG_PHOTO[:30]}" in prompt
    assert f"3. {PHOTOS[2]}" in prompt
    assert_whole(prompt, TITLE)


# --- AC5: the server's count wins -----------------------------------------------------------


def test_the_prompt_is_cut_until_the_servers_own_count_fits():
    client = DoubleCountingClient()

    story = tell(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert client.text_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert_clipped(prompt, LONG_IDEA)
    assert story.narration


@pytest.mark.parametrize(
    "client_type",
    [
        pytest.param(FakeClient, id="no-count"),
        pytest.param(SilentCountingClient, id="count-none"),
        pytest.param(FailingCountingClient, id="count-raises"),
    ],
)
def test_without_a_server_count_the_estimate_fits_the_prompt(client_type):
    client = client_type()

    story = tell(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert story.narration


# --- AC6: no call without room --------------------------------------------------------------


def assert_one_line_names_the_context(caplog: pytest.LogCaptureFixture, context: int):
    named = [record for record in error_records(caplog)
             if str(context) in re.findall(r"\d+", record.getMessage())]
    assert len(named) == 1, [record.getMessage() for record in error_records(caplog)]
    numbers = [int(n) for n in re.findall(r"\d+", named[0].getMessage())]
    assert any(n not in (context, 0) for n in numbers), named[0].getMessage()


def test_a_context_with_no_room_for_the_answer_sends_no_telling_call(caplog):
    client = FakeClient()

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell(client, context_tokens=SMALL_CONTEXT)

    assert client.prompts_of("tell") == []
    assert story.narration == ""
    assert_one_line_names_the_context(caplog, SMALL_CONTEXT)


def test_notes_alone_over_the_room_send_no_telling_call(caplog):
    client = FakeClient()
    notes = LONG_NOTES * 3

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell(client, context_tokens=CONTEXT, notes=notes)

    assert client.prompts_of("tell") == []
    assert story.narration == ""
    assert_one_line_names_the_context(caplog, CONTEXT)


# --- AC9: a cut answer is named in the story pass -------------------------------------------


@pytest.mark.parametrize("answer", TRUNCATED_ANSWERS.values(), ids=TRUNCATED_ANSWERS.keys())
def test_an_incomplete_telling_answer_is_logged_without_a_traceback(caplog, answer):
    client = FakeClient(tell_answer=answer)

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell(client, context_tokens=CONTEXT)

    errors = error_records(caplog)
    incomplete = [record for record in errors
                  if any(word in record.getMessage().lower()
                         for word in ("incomplete", "cut", "truncat"))]
    assert len(incomplete) == 1, [record.getMessage() for record in errors]
    assert all(record.exc_info is None for record in errors)
    assert story.narration == ""


# --- the dressing call keeps room for its own answer (verify rounds 2 and 6) -----------------

WIDE_CONTEXT = 8192
HUGE_IDEA = LONG_IDEA * 3
# The least a dressing call must leave free: the chat template plus a short answer (a few
# script entries, cards, a cast and a music line). The dress answer is not a story, so it
# is not held to the telling call's 2000 tokens.
DRESS_ANSWER_FLOOR = 256 + 256
OVERFULL_CAST = "".join(
    f"- voice_{i}: a warm, slow, low female voice for quiet family scenes, number {i}\n"
    for i in range(110)
)
AUTOMATIC_BRIEFS = [
    ("Grandma Nina blows out the candles on a big birthday cake while the grandchildren "
     "clap around the table vibe=festive palette=warm light=golden_hour quality=sharp "
     "subject=people place=Moscow when=2026-07-12T18:40 camera=Pixel 8 focal_length=24mm"),
    ("The grandchildren hold up a hand-painted poster with the number eighty in the "
     "garden vibe=playful palette=vivid light=daylight quality=sharp subject=people "
     "place=Moscow when=2026-07-12T17:05 camera=Pixel 8 focal_length=24mm iso=50"),
    ("The whole family sings at a long table under an old apple tree as the evening "
     "falls vibe=warm palette=amber light=dusk quality=soft subject=people place=Moscow "
     "when=2026-07-12T21:15 camera=Pixel 8 focal_length=24mm aperture=f/1.7"),
]


class QuarterCountingClient(FakeClient):
    """A server whose tokenizer counts one token per four characters."""

    def text_tokens(self, text: str) -> int:
        return -(-len(text) // 4)


class MixedCountingClient(FakeClient):
    """A server that counts as gemma was measured: ~3.15 characters per token for
    Russian, ~4.02 for English (PLAN.md, measurements)."""

    def text_tokens(self, text: str) -> int:
        cyrillic = sum(1 for char in text if "\u0400" <= char <= "\u04ff")
        return math.ceil(cyrillic / 3.15 + (len(text) - cyrillic) / 4.02)


def dress(client: FakeClient, *, context_tokens: int, speakers: str):
    return write_story(
        client, "gemma", title=TITLE, description=DESCRIPTION, edit=EDIT, language="ru",
        shots=AUTOMATIC_BRIEFS, photos=PHOTOS, notes=NOTES, idea=SHORT_IDEA,
        speakers=speakers, context_tokens=context_tokens)


def test_the_dressing_prompt_with_a_long_idea_fits_by_the_servers_count():
    client = QuarterCountingClient()

    tell(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    for prompt in dressing:
        assert client.text_tokens(prompt) + DRESS_ANSWER_FLOOR <= CONTEXT


def test_the_dressing_prompt_with_a_long_idea_fits_by_the_estimate_without_a_count():
    client = FakeClient()

    tell(client, context_tokens=WIDE_CONTEXT, idea=HUGE_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    for prompt in dressing:
        assert estimated_tokens(prompt) + DRESS_ANSWER_FLOOR <= WIDE_CONTEXT


def test_no_dressing_call_is_sent_when_its_prompt_cannot_fit():
    client = QuarterCountingClient()

    story = dress(client, context_tokens=CONTEXT, speakers=OVERFULL_CAST)

    assert client.prompts_of("tell"), [name for name, _ in client.calls]
    assert client.prompts_of("dress") == []
    assert story.narration


def test_an_ordinary_automatic_memory_is_dressed_and_an_overfull_one_is_not():
    from feed.voice import automatic_for_prompt

    ordinary = MixedCountingClient(tell_answer=json.dumps({"story": " ".join(LONG_PASSAGES)}))
    overfull = MixedCountingClient(tell_answer=json.dumps({"story": " ".join(LONG_PASSAGES)}))

    dressed = dress(ordinary, context_tokens=CONTEXT, speakers=automatic_for_prompt("ru", []))
    dress(overfull, context_tokens=CONTEXT, speakers=OVERFULL_CAST)

    assert ordinary.prompts_of("dress"), [name for name, _ in ordinary.calls]
    assert dressed.narrator == DRESSED["narrator"]
    assert overfull.prompts_of("dress") == []


# --- a failed count does not cost a short memory its dressing (verify round 3) ----------------


@pytest.mark.parametrize(
    "client_type",
    [
        pytest.param(FailingCountingClient, id="count-raises"),
        pytest.param(SilentCountingClient, id="count-none"),
    ],
)
def test_a_short_memory_is_still_dressed_when_the_server_cannot_count(client_type):
    client = client_type()

    story = tell(client, context_tokens=CONTEXT)

    assert client.prompts_of("dress"), [name for name, _ in client.calls]
    assert story.narrator == DRESSED["narrator"]


# --- without a count, the dressing call sees the memory's texts whole, as on main (round 4) ---

MUSIC_IDEA = ("Смешной тост для бабушки Нины на её восьмидесятилетие, с добрыми шутками про "
              "дачу и танцы, а музыка пусть будет весёлым джазовым фортепиано")
LONG_PASSAGES = [
    ("Мы приехали к бабушке Нине рано утром, когда над дачей ещё висел туман, и сразу "
     "начали накрывать длинный стол в саду под старой яблоней."),
    ("Бабушка смеялась над каждым тостом, вспоминала, как в молодости танцевала по "
     "субботам в городском парке, и требовала, чтобы мы танцевали тоже."),
    ("Поздно вечером мы пели её любимые песни под гитару, задували свечи на огромном "
     "торте и разошлись по домам совершенно счастливыми людьми."),
]


@pytest.mark.parametrize(
    "client_type",
    [
        pytest.param(FailingCountingClient, id="count-raises"),
        pytest.param(SilentCountingClient, id="count-none"),
    ],
)
def test_without_a_count_the_dressing_prompt_carries_the_idea_and_passages_whole(client_type):
    client = client_type(tell_answer=json.dumps({"story": " ".join(LONG_PASSAGES)}))

    tell(client, context_tokens=CONTEXT, idea=MUSIC_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    assert_whole(dressing[0], MUSIC_IDEA)
    for passage in LONG_PASSAGES:
        assert_whole(dressing[0], passage)
