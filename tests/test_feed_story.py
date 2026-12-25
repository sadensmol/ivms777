"""The story pass (design §11.1) — TWO stages.

1. **Tell**: prose, in the film's language, with a beginning, a middle and an end.
   No photographs, no cards, no cast — that output shape was what turned every film
   into one caption per picture.
2. **Cut and dress**: which photograph carries each sentence, plus the title cards, the
   narrator, any per-passage voice and the score plan. It never rewrites a word.

Between them the prose is repaired against what was asked for: the film's language, its
length, and every one of the viewer's notes.
"""

import itertools
import json
import logging
import math
import random
import re
from itertools import pairwise

import httpx
import pytest

from albums.memory_store import Memory, add_tribute, replace_memories
from feed.build import build_presentation
from feed.director import direct
from feed.language import DEFAULT, LANGUAGES, get_language, set_language
from feed.signals import ShotSignal, read_signals, span
from feed.story import (
    MAX_REWRITES,
    RESERVED_TOKENS,
    Story,
    in_time_order,
    match_photographs,
    narration_words,
    sentences,
    story_problems,
    write_story,
)
from storage.local import LocalStorage
from tests.factories import add_person, add_photo
from tests.test_feed_build import (
    BAD_PROSE,
    ONE_DAY_CLAIM,
    ONE_DAY_PROSE,
    ONE_DAY_TELL_MARKS,
    OWNER,
    REPEATED_RUN,
    REVIEW_OK,
    FakeModels,
    SpanModels,
    StoryClient,
    add_memory,
    edit_of,
    photo_line,
    told_span,
)

# Which call a prompt is — the fake has to answer five different ones.
# The one-day tell, and the tell of a film whose photographs are undated or over several days.
TELL_MARKS = ("ЧТО ЭТО ЗА ДЕНЬ", "WHAT THE DAY WAS", "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ", "WHAT THIS MEMORY IS")
# The story check reads the story before it is cut (§11.1); its answer is not asked for here.
REVIEW_MARKS = ("REVIEW THE STORY", "ПРОВЕРЬ РАССКАЗ")
EXPAND_MARKS = ("Допиши", "more sentences")
WEAVE_MARKS = ("ПРЕДЛОЖЕНИЕ", "SENTENCE:")
MATCH_MARKS = ("Which numbered photograph",)

# Sentences long enough to be their own BEAT — a passage holds a photograph for as long
# as it is spoken, so short clauses are joined (`_MIN_SENTENCE_CHARS`).
PROSE = ("Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
         "Было очень холодно, но город казался невероятно красивым. "
         "Мы гуляли допоздна и вернулись домой совершенно счастливыми.")
ENGLISH_PROSE = ("We got into Tbilisi late in the evening and went straight out. "
                 "It was bitterly cold, and the whole city looked beautiful. "
                 "We walked until midnight and came home very happy.")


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
    """Answers every stage. `payload` is the cut-and-dress answer, and `votes` the
    per-sentence matches in turn, each a raw reply or an Exception to raise."""

    def __init__(self, payload, prose=PROSE, woven="", extra="", translated=None, votes=()):
        self.payload = payload
        self.votes = list(votes)
        self.prose = prose
        self.woven = woven
        self.extra = extra
        self.translated = translated
        self.calls = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append({"model": model, "messages": messages, "schema": json_schema,
                           "stage": which, "prompt": prompt, "kw": kw})
        if isinstance(self.payload, Exception):
            raise self.payload
        if which == "tell":
            return json.dumps({"story": self.prose})
        if which == "translate":
            return json.dumps({"story": self.prose if self.translated is None
                               else self.translated})
        if which == "expand":
            return json.dumps({"story": self.extra})
        if which == "weave":
            return json.dumps({"text": self.woven})
        if which == "match":
            return self.vote()
        return self.payload

    def vote(self):
        answer = self.votes.pop(0) if self.votes else "{}"
        if isinstance(answer, Exception):
            raise answer
        return answer

    def prompt_of(self, which):
        return next(c["prompt"] for c in self.calls if c["stage"] == which)

    def staged(self, which):
        return [c for c in self.calls if c["stage"] == which]


def sig(pid, shot_at=None):
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=shot_at,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT = direct([sig(1), sig(2)])
# The dress answer: sentence -> photograph, plus the film's furniture.
GOOD = json.dumps({
    "script": [{"sentence": 1, "shot": 1, "voice": ""},
               {"sentence": 2, "shot": 2, "voice": ""},
               {"sentence": 3, "shot": 1, "voice": ""}],
    "narration": "",
    "narrator": "xenia",
    "cards": [{"sentence": 1, "text": "Golden light"}],
    "music_prompt": "warm ambient drone",
})


# --- stage 1: the story ---------------------------------------------------------------


def test_the_narration_is_the_story_that_was_told():
    story = write_story(FakeClient(GOOD), "gemma", title="Beach day",
                        description="Warm.", edit=EDIT, language="ru")
    assert story.narration == PROSE


def test_the_story_is_asked_for_as_a_story_not_as_captions():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru")
    told = client.prompt_of("tell")
    assert "РАССКАЗ, А НЕ ПОДПИСИ К ФОТО" in told
    assert "начало, середина и КОНЕЦ" in told
    # The photographs are NOT in this call: their bookkeeping is what produced captions.
    assert "photograph" not in told.lower()


def test_the_story_call_carries_the_memorys_own_facts():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="Halloween", description="In Tbilisi.",
                edit=EDIT, language="ru", facts="3 photographs. Where: Tbilisi.")
    told = client.prompt_of("tell")
    assert "Halloween" in told and "In Tbilisi." in told and "Where: Tbilisi." in told


def test_the_story_is_told_from_what_the_photographs_show():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                photos=["Five young men around a campfire with guitars.",
                        "Two men by a light-coloured SUV at the edge of the trees."])
    told = client.prompt_of("tell")
    assert "1. Five young men around a campfire with guitars." in told
    assert "2. Two men by a light-coloured SUV" in told


def test_the_story_call_is_not_shown_the_guessed_labels():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                digest="Season and weather: rain.", facts="2 photographs.")
    told = client.prompt_of("tell")
    assert "2 photographs." in told
    assert "rain" not in told


def test_more_story_is_asked_for_from_the_same_photographs():
    client = FakeClient(GOOD, prose="Было темно.", extra="")
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                photos=["Five young men around a campfire with guitars."])
    assert "campfire with guitars" in client.prompt_of("expand")


def test_english_asks_in_english():
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="en")
    assert "WHAT THE DAY WAS" in client.prompt_of("tell")


def test_english_is_the_default_language():
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)
    write_story(client, "gemma", title="T", description="D", edit=EDIT)
    assert "WHAT THE DAY WAS" in client.prompt_of("tell")


def test_a_story_that_cannot_be_written_leaves_a_wordless_film():
    client = FakeClient(GOOD, prose="")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert story.narration == ""
    assert story.music_prompt                      # the film still gets a score brief


def test_a_raising_client_degrades_rather_than_propagating():
    story = write_story(FakeClient(RuntimeError("boom")), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.narration == ""


def test_sentences_split_the_story_into_passages():
    assert sentences(PROSE) == [
        "Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять.",
        "Было очень холодно, но город казался невероятно красивым.",
        "Мы гуляли допоздна и вернулись домой совершенно счастливыми.",
    ]


def test_short_sentences_are_joined_into_one_beat():
    # A passage holds a photograph for as long as it is spoken; four-word sentences
    # would cut the film every two seconds.
    assert sentences("Было темно. Дул ветер. Мы стояли и молчали, не понимая ничего.") == [
        "Было темно. Дул ветер. Мы стояли и молчали, не понимая ничего.",
    ]


# A real Russian film's narration: fourteen sentences, thirteen of them under 45
# characters. The old join glued every one onto the one before and returned TWO
# passages, so a six-photo memory played as a two-photo film.
SHORT_SENTENCES = (
    "Помнишь тот день? Мы были в лесу. Дорожка грязная, а дождь хлестал по листве. "
    "Мы собрались вместе. Гитары лежали, огонь потрескивал. Это было то время. "
    "Чувствовалось то знакомое, тягучее счастье. Было немного скучно, но это было "
    "хорошо. Мы смеялись, спорили о чем-то пустом. Обнимались, и тепло от огня "
    "обволакивало. В этом хаосе была вся наша привязанность. Время текло медленно, "
    "как густой мёд. Мы просто были. И в этом моменте, среди сырости и темноты, всё "
    "казалось совершенным.")


def test_a_join_stops_once_the_passage_is_long_enough():
    passages = sentences(SHORT_SENTENCES)
    assert len(passages) == 7
    assert " ".join(passages) == SHORT_SENTENCES


def test_a_short_last_sentence_joins_the_passage_before_it():
    long = "Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять."
    assert sentences(f"{long} Было темно.") == [f"{long} Было темно."]


def test_the_story_is_never_cut_into_fewer_passages_than_photographs():
    passages = sentences(SHORT_SENTENCES, at_least=12)
    assert len(passages) >= 12
    assert " ".join(passages) == SHORT_SENTENCES


# --- the language guarantee ------------------------------------------------------------


def test_a_story_told_in_the_wrong_language_is_translated():
    # Composing in a second language is hard for a small model; translating what it can
    # already see is not.
    client = FakeClient(GOOD, prose="It was a cold evening in Tbilisi and we walked.",
                        translated=PROSE)
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert story.narration == PROSE
    assert client.staged("translate")


def test_an_untranslatable_story_plays_silent_rather_than_in_the_wrong_language():
    # A Russian voice reading English word by word is worse than no narration (§11.1).
    client = FakeClient(GOOD, prose="Still English.", translated="Still English.")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert story.narration == ""


def test_english_is_never_translated():
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="en")
    assert not client.staged("translate")


# --- the length guarantee --------------------------------------------------------------


SHORT_PROSE = "Мы приехали."


def test_a_story_far_short_of_its_band_is_carried_on():
    client = FakeClient(GOOD, prose=SHORT_PROSE,
                        extra="Потом мы вышли на улицу. Вечер закончился тихо.")
    story = write_story(client, "gemma", title="T", description="D",
                        edit=direct([sig(i) for i in range(1, 6)]), language="ru")
    assert "вышли на улицу" in story.narration
    assert client.staged("expand")


def test_the_extension_never_repeats_a_sentence():
    client = FakeClient(GOOD, prose=SHORT_PROSE,
                        extra="Мы приехали. Вечер закончился тихо.")
    story = write_story(client, "gemma", title="T", description="D",
                        edit=direct([sig(i) for i in range(1, 6)]), language="ru")
    assert story.narration.count("Мы приехали.") == 1


def test_a_story_already_long_enough_is_not_extended():
    client = FakeClient(GOOD, prose="Это было длинное и подробное предложение. " * 20)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru")
    assert not client.staged("expand")


def test_the_word_budget_pays_for_every_note():
    from feed.story import WORDS_PER_NOTE

    bare, with_notes = narration_words(3), narration_words(3, 2)
    assert with_notes[0] - bare[0] == 2 * WORDS_PER_NOTE
    assert with_notes[1] - bare[1] == 2 * WORDS_PER_NOTE


def test_the_story_call_asks_for_the_bigger_budget_when_notes_are_present():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes="  [at 0:00, about 0% of the way through] это Юля")
    low, high = narration_words(len(EDIT.shots), 1)
    assert f"{low}-{high}" in client.prompt_of("tell")


# --- the note guarantee (§11.3) --------------------------------------------------------


NOTE = ("  [at 0:14, about 66% of the way through, looking at photograph 3] вдруг Юле "
        "показалось что ее отражение в зеркале сверкает красными глазами")


def test_a_note_the_story_ignored_is_woven_into_its_sentence():
    client = FakeClient(GOOD, woven="Юле показалось, что отражение сверкает красными "
                                    "глазами.")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru", notes=NOTE)
    assert "красными глазами" in story.narration
    assert len(story.script) == 3                        # rewritten, not appended


def test_the_rewrite_is_asked_for_in_the_films_language():
    client = FakeClient(GOOD, woven="Юле показалось, что отражение сверкает красными "
                                    "глазами.")
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes=NOTE)
    assert "ПРЕДЛОЖЕНИЕ" in client.prompt_of("weave")


def test_a_rewrite_that_does_not_carry_the_note_falls_back_to_the_verbatim_insert():
    client = FakeClient(GOOD, woven="Совершенно другое предложение.")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru", notes=NOTE)
    assert "красными глазами" in story.narration
    assert len(story.script) == 4                        # inserted


def test_the_insert_lands_where_the_viewer_was_standing():
    client = FakeClient(GOOD, woven="")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru", notes=NOTE)
    said = sentences(story.narration)
    assert any("красными" in text for text in said[1:])   # 66% of three sentences


def test_a_bracket_is_never_narrated():
    notes = "  [at 0:00, about 0% of the way through] [суровый мужской голос] это утро"
    client = FakeClient(GOOD, woven="")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru", notes=notes)
    assert "это утро" in story.narration
    assert "суровый" not in story.narration


def test_a_note_in_another_language_is_left_to_the_model():
    # A Russian voice reading English phonetically is worse than a missing sentence.
    notes = "  [at 0:14, about 66% of the way through] her eyes were red in the mirror"
    client = FakeClient(GOOD, woven="")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru", notes=notes)
    assert "her eyes" not in story.narration


def test_a_covered_note_is_left_alone():
    covered = ("  [at 0:00, about 0% of the way through] мы приехали в Тбилиси "
               "поздним ветреным вечером")
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes=covered)
    assert not client.staged("weave")


# --- stage 2: the cut and the dressing -------------------------------------------------


def test_every_sentence_gets_a_photograph():
    story = write_story(FakeClient(GOOD), "gemma", title="T", description="D",
                        edit=EDIT, language="ru")
    assert len(story.script) == 3
    assert all(0 <= shot < len(EDIT.shots) for shot, _ in story.script)


def test_a_photograph_the_matching_call_left_out_stays_out_of_the_film():
    # GOOD puts sentences 1-3 over photographs 1, 2, 1. The time guard holds 2 for the
    # third, which then moves on to the unshown photograph 3 instead of repeating 2
    # (TECH-86); only a film with fewer passages than photographs leaves one out.
    edit = direct([sig(1), sig(2), sig(3)])
    story = write_story(FakeClient(GOOD), "gemma", title="T", description="D",
                        edit=edit, language="ru")
    assert [shot for shot, _ in story.script] == [0, 1, 2]
    assert story.narration == PROSE


def test_a_story_with_fewer_sentences_than_photographs_is_extended():
    # Long enough in WORDS, so the length repair stays quiet — but three sentences
    # cannot carry four photographs, so the follow-up is asked for more.
    prose = ("Мы приехали в старый Тбилиси поздним ветреным вечером, бросили вещи в "
             "маленькой гостинице и сразу пошли гулять по узким улицам. "
             "Было очень холодно, ветер дул с реки, но город с его огнями и балконами "
             "казался нам невероятно красивым и совсем родным. "
             "Мы гуляли допоздна, заходили в крошечные кафе, пили горячее вино и "
             "вернулись домой совершенно счастливыми и уставшими.")
    extra = "Под утро город затих, и мы долго смотрели на пустые мокрые улицы."
    edit = direct([sig(i) for i in range(1, 5)])
    client = FakeClient(GOOD, prose=prose, extra=extra)
    story = write_story(client, "gemma", title="T", description="D", edit=edit,
                        language="ru")
    assert len(client.staged("expand")) == 1
    assert len(story.script) == 4


def test_the_words_are_ours_not_the_matching_calls():
    # The matching call cannot rewrite the story: it only points at sentences.
    payload = json.loads(GOOD)
    payload["script"][0]["text"] = "SOMETHING THE MODEL MADE UP"
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert "MADE UP" not in story.narration


def test_a_sentence_the_matching_call_forgot_is_still_in_the_film():
    payload = json.loads(GOOD)
    payload["script"] = [{"sentence": 1, "shot": 1, "voice": ""}]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert len(story.script) == 3
    assert story.narration == PROSE


def test_an_unusable_match_still_lays_the_story_over_the_photographs():
    payload = json.loads(GOOD)
    payload["script"] = "nonsense"
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert len(story.script) == 3
    assert story.narration == PROSE


def test_the_matching_call_is_shown_the_photographs_and_the_sentences():
    client = FakeClient(GOOD)
    edit = direct([sig(1), sig(2)])
    from feed.director import with_lines

    edit = with_lines(edit, ["caption 1", "caption 2"])
    write_story(client, "gemma", title="T", description="D", edit=edit, language="ru")
    dressed = client.prompt_of("dress")
    assert "2 shots" in dressed
    assert "caption 1" in dressed and "caption 2" in dressed
    assert "1. Мы приехали в Тбилиси поздним ветреным вечером" in dressed


def test_a_schema_is_always_sent():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru")
    schema = next(c["schema"] for c in client.calls if c["stage"] == "dress")
    assert schema["required"] == ["script", "cards", "music_prompt", "narrator"]
    assert schema["properties"]["script"]["items"]["required"] == [
        "shot", "sentence", "voice",
    ]


def test_title_cards_are_sparse_and_bounded():
    from feed.story import MAX_TITLE_CARDS

    payload = json.loads(GOOD)
    payload["cards"] = [{"sentence": 1, "text": f"card {i}"} for i in range(20)]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert len(story.cards) <= MAX_TITLE_CARDS


def test_a_card_pointing_outside_the_film_is_dropped():
    payload = json.loads(GOOD)
    payload["cards"] = [{"sentence": 99, "text": "nowhere"}]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.cards == ()


def test_lines_for_leaves_untitled_shots_blank():
    story = write_story(FakeClient(GOOD), "gemma", title="T", description="D",
                        edit=EDIT, language="ru")
    assert story.lines_for(3) == ["Golden light", "", ""]


def test_the_fallback_music_prompt_is_still_atmospheric():
    payload = json.loads(GOOD)
    payload["music_prompt"] = ""
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="Birthday",
                        description="D", edit=EDIT, language="ru")
    assert "Birthday" in story.music_prompt


def test_the_score_plan_is_parsed_as_zero_based_sentences():
    payload = json.loads(GOOD)
    payload["score"] = [{"from": 1, "brief": "solo piano"},
                        {"from": 3, "brief": "strings swell"}]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.score == ((0, "solo piano"), (2, "strings swell"))


def test_a_score_change_pointing_past_the_script_is_dropped():
    payload = json.loads(GOOD)
    payload["score"] = [{"from": 1, "brief": "piano"}, {"from": 99, "brief": "brass"}]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.score == ((0, "piano"),)


def test_the_matching_prompt_asks_where_the_music_changes():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru")
    assert "WHERE THE MUSIC CHANGES" in client.prompt_of("dress")


def test_the_narrator_is_carried_through():
    story = write_story(FakeClient(GOOD), "gemma", title="T", description="D",
                        edit=EDIT, language="ru")
    assert story.narrator == "xenia"


def test_a_bracket_with_no_voice_cast_makes_the_matching_call_ask_again():
    client = FakeClient(GOOD, woven="")
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes="  [at 0:00, about 0% of the way through] [хриплый голос] тут",
                speakers="  aidar — male, deep: low and rough")
    assert len(client.staged("dress")) == 2


VOICE_NOTE = "  [at 0:00, about 0% of the way through] [хриплый голос] тут"
CASTING_CLAUSE = "cast a speaker like that for THAT passage"


def test_a_film_with_speakers_is_told_to_cast_a_bracket():
    client = FakeClient(GOOD, woven="")
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes=VOICE_NOTE, speakers="  aidar — male, deep: low and rough")
    prompt = client.prompt_of("dress")
    assert CASTING_CLAUSE in prompt
    assert "THE VOICES YOU MAY CAST" in prompt


def test_a_chosen_narrator_reads_every_passage_and_a_bracket_casts_no_one():
    client = FakeClient(GOOD, woven="")
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                notes=VOICE_NOTE)
    prompt = client.prompt_of("dress")
    assert CASTING_CLAUSE not in prompt
    assert "THE VOICES YOU MAY CAST" not in prompt
    assert "reads ALL passages" in prompt
    assert "ANYTHING IN [SQUARE BRACKETS] IS AN INSTRUCTION" in prompt
    assert "A bracket about the music belongs in `music_prompt`" in prompt
    assert len(client.staged("dress")) == 1                 # no retry for a cast


def test_a_cast_voice_survives_the_match():
    payload = json.loads(GOOD)
    payload["script"][0]["voice"] = "aidar"
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.voices[0] == "aidar"


# --- the prompt fits the server (§11.1) ------------------------------------------------


def _long_edit(count=40):
    return direct([sig(i) for i in range(1, count + 1)], max_shots=count)


def _briefs(count=40):
    return [f"A very long photograph brief number {i}. " * 20 for i in range(1, count + 1)]


def test_the_matching_prompt_is_cut_to_what_the_server_accepts():
    from feed.story import CHARS_PER_TOKEN, dress_reserved_tokens

    client = FakeClient(GOOD)
    story = write_story(client, "gemma", title="T", description="D", edit=_long_edit(),
                        shots=_briefs(), language="ru", context_tokens=8192)
    prompt = client.prompt_of("dress")
    reserved = dress_reserved_tokens(len(story.script))
    assert len(prompt) / CHARS_PER_TOKEN + reserved <= 8192


class _DressCountedOver(FakeClient):
    """A server that counts every dressing prompt at 3500 tokens, and the rest at one
    token per four characters."""

    def text_tokens(self, text):
        return 3500 if stage(text) == "dress" else -(-len(text) // 4)


def test_a_dressing_prompt_the_server_counts_over_its_room_is_not_sent(caplog):
    client = _DressCountedOver(GOOD)

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                            language="ru", context_tokens=4096)

    assert client.staged("dress") == []
    assert story.narration
    assert any("dressing prompt" in record.getMessage() for record in caplog.records)


def test_every_photograph_is_still_listed_when_the_prompt_is_cut():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=_long_edit(),
                shots=_briefs(), language="ru", context_tokens=8192)
    prompt = client.prompt_of("dress")
    assert all(f"\n{i}. " in prompt for i in range(1, 41))


def test_an_unknown_context_trims_nothing():
    client = FakeClient(GOOD)
    briefs = _briefs()
    write_story(client, "gemma", title="T", description="D", edit=_long_edit(),
                shots=briefs, language="ru", context_tokens=None)
    assert briefs[0] in client.prompt_of("dress")


def test_a_brief_never_shrinks_below_the_floor():
    from feed.story import MIN_BRIEF_CHARS, brief_chars

    assert brief_chars(40, fixed_chars=100_000, context_tokens=2048) == MIN_BRIEF_CHARS


# --- malformed answers -----------------------------------------------------------------


def test_a_fenced_json_answer_is_parsed():
    client = FakeClient(f"```json\n{GOOD}\n```")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert story.cards == ((0, "Golden light"),)


def test_json_with_chatter_around_it_is_recovered():
    client = FakeClient(f"Sure! Here it is:\n{GOOD}\nHope that helps.")
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert story.cards == ((0, "Golden light"),)


def test_an_unparseable_match_still_leaves_the_story():
    story = write_story(FakeClient("not json at all"), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.narration == PROSE
    assert len(story.script) == 3


# --- the film's language setting -------------------------------------------------------


def test_language_defaults_to_english(conn):
    assert get_language(conn, 1) == DEFAULT


def test_language_round_trips(conn):
    for language in LANGUAGES:
        set_language(conn, 1, language)
        assert get_language(conn, 1) == language


def test_an_unknown_language_is_rejected(conn):
    with pytest.raises(ValueError):
        set_language(conn, 1, "de")


def test_a_stored_junk_language_degrades_to_the_default(conn):
    from db.settings import set_setting

    set_setting(conn, 1, "feed_language", "klingon")
    assert get_language(conn, 1) == DEFAULT


def test_a_bracket_the_story_copied_in_is_never_narrated():
    # Measured: the story pass put "[суровый мужской голос]" in its first sentence and
    # the voice read it aloud (§11.3).
    client = FakeClient(GOOD, prose="[суровый мужской голос] " + PROSE)
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert "суровый" not in story.narration
    assert story.narration.startswith("Мы приехали")


#
# The expected photographs are always a passage's own vote, else the SELECTED stage-2
# answer's. Nothing relabels a photograph.

TOLD = ["Sentence A.", "Sentence B.", "Sentence C.", "Sentence D."]
EDIT3 = direct([sig(1), sig(2), sig(3)])
SPEAKERS = "  aidar — male, deep: low and rough"


class DressClient(FakeClient):
    """Answers each stage-2 call with the next payload; an Exception is raised."""

    def __init__(self, *dresses, votes=()):
        super().__init__(None, votes=votes)
        self.dresses = list(dresses)

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        self.calls.append({"stage": stage(prompt), "prompt": prompt, "schema": json_schema,
                           "kw": kw})
        if stage(prompt) == "match":
            return self.vote()
        answer = self.dresses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def dress_answer(photos, voices=None, **extra):
    """A stage-2 answer: sentence i+1 over photograph photos[i]+1."""
    voices = voices or [""] * len(photos)
    return json.dumps({
        "script": [{"sentence": i + 1, "shot": photo + 1, "voice": voice}
                   for i, (photo, voice) in enumerate(zip(photos, voices))],
        "narration": "",
        **extra,
    })


def votes(*photos):
    """Per-sentence matches: 0-based photographs, as the 1-based replies a model gives."""
    return [json.dumps({"photo": photo + 1}) for photo in photos]


FIRST = dress_answer([2, 0, 2, 1], ["", "aidar", "", ""], narrator="xenia",
                     cards=[{"sentence": 2, "text": "The turn"}],
                     score=[{"from": 1, "brief": "solo piano"}],
                     music_prompt="warm strings")
# The first answer as the selected Story: its words, photographs and furniture.
SELECTED = {
    "narration": " ".join(TOLD),
    "cards": ((1, "The turn"),),
    "music_prompt": "warm strings",
    "narrator": "xenia",
    "script": ((2, TOLD[0]), (0, TOLD[1]), (2, TOLD[2]), (1, TOLD[3])),
    "voices": ("", "aidar", "", ""),
    "score": ((0, "solo piano"),),
}


def dress(client, told=TOLD, edit=EDIT3, notes="", speakers="", photos=None):
    from feed.story import _dress

    return _dress(client, "gemma", told, "T", "D", edit, None, "en", "", notes, "",
                  speakers, None, photos)


@pytest.mark.parametrize(("photos", "expected"), [
    ([0, 1, 0, 2], True),
    ([2, 0, 2, 1], False),
    ([0, 0, 2, 1], False),
    ([], True),
])
def test_introduces_in_order_checks_first_appearances_only(photos, expected):
    from feed.story import introduces_in_order

    assert introduces_in_order(photos) is expected


def test_the_script_is_parsed_in_told_order_with_each_voice_on_its_sentence():
    from feed.story import _script

    told = ["A", "B", "C", "D", "E"]
    raw = [
        {"sentence": 3, "shot": 2, "voice": "v3"},
        "junk",
        {"sentence": 2, "shot": 3, "voice": "v2"},
        {"sentence": 3, "shot": 1, "voice": "duplicate"},
        {"sentence": "x", "shot": 1, "voice": "malformed"},
        {"sentence": 5, "shot": 1, "voice": "v5"},
    ]
    script, voices, matched = _script(raw, 3, told)
    # Sentence 1 is missing: it takes the next accepted sentence's photograph (2's).
    # Sentence 4 is missing: it takes the photograph of the sentence before it (3's).
    assert script == ((2, "A"), (2, "B"), (1, "C"), (1, "D"), (0, "E"))
    assert voices == ("", "v2", "v3", "", "v5")
    assert matched is True


@pytest.mark.parametrize("raw", [
    "nonsense",
    [],
    ["junk", {"sentence": 9, "shot": 1}, {"shot": 1, "voice": ""}],
])
def test_a_script_with_nothing_accepted_is_the_even_fallback(raw):
    from feed.story import _script

    script, voices, matched = _script(raw, 3, TOLD)
    assert [photo for photo, _ in script] == [0, 0, 1, 2]
    assert [text for _, text in script] == TOLD
    assert voices == ("", "", "", "")
    assert matched is False


def test_a_card_names_a_sentence_and_lands_on_that_passage():
    from feed.story import MAX_TITLE_CARDS, _cards

    assert _cards([{"sentence": 3, "text": "Home"}], 4) == ((2, "Home"),)
    assert _cards([{"sentence": 5, "text": "Past the end"}], 4) == ()
    assert _cards([{"shot": 1, "text": "Old key"}], 4) == ()
    many = [{"sentence": 1, "text": f"card {i}"} for i in range(20)]
    assert len(_cards(many, 4)) == MAX_TITLE_CARDS


def test_a_card_on_a_returning_passage_stays_on_that_passage():
    payload = json.loads(GOOD)
    payload["cards"] = [{"sentence": 3, "text": "Back again"}]
    story = write_story(FakeClient(json.dumps(payload)), "gemma", title="T",
                        description="D", edit=EDIT, language="ru")
    assert story.script[2][0] == story.script[1][0]
    assert story.lines_for(len(story.script)) == ["", "", "Back again"]


def test_the_schema_and_prompt_ask_for_a_cards_sentence_and_no_order_or_coverage():
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru")
    call = next(c for c in client.calls if c["stage"] == "dress")
    assert call["schema"]["properties"]["cards"]["items"]["required"] == ["sentence", "text"]
    assert '{"sentence": <1-based sentence number>, "text": "..."}' in call["prompt"]
    assert "EVERY photograph at least once" not in call["prompt"]
    assert "Introduce the photographs" not in call["prompt"]


def test_an_answer_in_the_memorys_order_is_kept_with_no_second_stage_2_call():
    client = FakeClient(GOOD)                         # stage 2: photographs [0, 1, 0]
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language="ru")
    assert [photo for photo, _ in story.script] == [0, 1, 1]
    assert len(client.staged("dress")) == 1
    assert story.memory_order == "kept"


def test_a_sentence_moves_to_the_photograph_it_describes():
    # The film of 2026-11-04: the two cats' sentence was on photograph 3, the one cat.
    told = ["The cat and her.", "The girl.", "The blanket.", "The light.",
            "Two cats in a basket.", "The end."]
    client = DressClient(dress_answer([0, 2, 1, 3, 2, 3]), votes=votes(0, 2, 1, 3, 3, 3))
    story = dress(client, told=told, edit=direct([sig(i) for i in range(1, 5)]))
    assert story.script[4] == (3, "Two cats in a basket.")
    assert story.votes == (0, 2, 1, 3, 3, 3)
    assert story.memory_order == "broken"


def test_each_passage_is_matched_on_its_own_at_temperature_0():
    client = DressClient(FIRST)
    dress(client, photos=["Two cats.", "A girl.", "One cat."])
    calls = client.staged("match")
    assert len(calls) == len(TOLD)
    for call, sentence in zip(calls, TOLD):
        assert [text for text in TOLD if text in call["prompt"]] == [sentence]
        assert "1. Two cats.\n2. A girl.\n3. One cat." in call["prompt"]
        assert "order" not in call["prompt"].lower()
        assert call["kw"]["temperature"] == 0
        assert call["schema"]["properties"] == {"photo": {"type": "integer"}}
        assert call["schema"]["required"] == ["photo"]


@pytest.mark.parametrize(("photos", "listed"), [
    (["DESCRIPTION 1", "DESCRIPTION 2"], "1. DESCRIPTION 1\n2. DESCRIPTION 2"),
    (None, "1. BRIEF 1\n2. BRIEF 2"),
], ids=["descriptions", "briefs"])
def test_a_sentence_is_matched_against_the_descriptions_else_the_briefs(photos, listed):
    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=EDIT, language="ru",
                shots=["BRIEF 1", "BRIEF 2"], photos=photos)
    assert listed in client.prompt_of("match")


def test_every_matching_prompt_fits_the_server_and_lists_every_photograph():
    from feed.story import CHARS_PER_TOKEN, RESERVED_TOKENS

    client = FakeClient(GOOD)
    write_story(client, "gemma", title="T", description="D", edit=_long_edit(),
                shots=_briefs(), language="ru", context_tokens=8192)
    prompts = [call["prompt"] for call in client.staged("match")]
    assert prompts
    for prompt in prompts:
        assert len(prompt) / CHARS_PER_TOKEN + RESERVED_TOKENS <= 8192
        assert "\n40. A very long" in prompt


def test_a_correct_return_stays_with_an_unused_third_photograph():
    # The return to photograph 1 is held at 2 by the time guard, then moves on to the
    # unused photograph 3 (TECH-86).
    client = DressClient(dress_answer([0, 2, 1]), votes=votes(0, 1, 0))
    story = dress(client, told=TOLD[:3])
    assert [photo for photo, _ in story.script] == [0, 1, 2]
    assert story.memory_order == "kept"


def test_stage_2s_repeat_stays_with_an_unused_third_photograph():
    story = dress(DressClient(dress_answer([0, 1, 0])), told=TOLD[:3])
    assert [photo for photo, _ in story.script] == [0, 1, 2]
    assert story.votes == (None, None, None)


def test_a_photograph_no_sentence_is_about_is_logged(caplog):
    with caplog.at_level("INFO", logger="feed.story"):
        dress(DressClient(dress_answer([0, 1])), told=TOLD[:2])
    assert "no sentence is about photographs [2]" in caplog.text


def test_out_of_order_matches_stay_with_no_further_call():
    client = DressClient(dress_answer([0, 1, 0, 2]), votes=votes(2, 0, 2, 1))
    story = dress(client)
    # The guard plays [0, 0, 2, 2]; each repeat moves on where a photograph fits (TECH-86).
    assert [photo for photo, _ in story.script] == [0, 1, 2, 2]
    assert [text for _, text in story.script] == TOLD
    assert story.memory_order == "broken"
    assert len(client.staged("dress")) == 1


def test_a_match_changes_only_the_photographs():
    story = dress(DressClient(FIRST, votes=votes(0, 1, 0, 2)))
    assert story == Story(**{**SELECTED,
                             "script": ((0, TOLD[0]), (1, TOLD[1]), (1, TOLD[2]),
                                        (2, TOLD[3]))},
                          votes=(0, 1, 0, 2), memory_order="kept", held=(2,))


def test_a_voice_cast_by_the_voice_retry_survives_the_match():
    client = DressClient(
        dress_answer([0, 1, 0, 2]),                              # no voice cast
        dress_answer([2, 0, 2, 1], ["", "aidar", "", ""]),       # cast
        votes=votes(0, 1, 0, 2),
    )
    story = dress(client, notes=VOICE_NOTE, speakers=SPEAKERS)
    assert len(client.staged("dress")) == 2
    assert [photo for photo, _ in story.script] == [0, 1, 1, 2]
    assert story.voices == ("", "aidar", "", "")


@pytest.mark.parametrize("unusable", [
    "this is not json",
    "{}",
    "[2]",
    '{"photo": 0}',
    '{"photo": 4}',
    '{"photo": null}',
    '{"photo": "x"}',
    '{"photo": true}',
    '{"photo": 1.5}',
])
def test_an_unusable_answer_keeps_stage_2s_photograph_and_the_calls_go_on(unusable):
    client = DressClient(FIRST, votes=[unusable, *votes(1, 0, 2)])
    story = dress(client)
    # Every photograph is shown, in time order; the one repeat comes where it moves least
    # (TECH-86).
    assert [photo for photo, _ in story.script] == [0, 1, 1, 2]
    assert story.votes == (None, 1, 0, 2)
    assert len(client.staged("match")) == 4


def test_a_raised_match_stops_the_calls_and_stage_2_stands_from_there():
    client = DressClient(FIRST, votes=[*votes(1), RuntimeError("the server went away"),
                                       *votes(0, 0)])
    story = dress(client)
    assert [photo for photo, _ in story.script] == [0, 1, 2, 2]
    assert story.votes == (1, None, None, None)
    assert len(client.staged("match")) == 2


def test_a_film_with_no_votes_is_stage_2s_film():
    story = dress(DressClient(FIRST))
    assert story == Story(**{**SELECTED,
                             "script": ((0, TOLD[0]), (1, TOLD[1]), (2, TOLD[2]),
                                        (2, TOLD[3]))},
                          votes=(None,) * 4, memory_order="broken", held=(0, 1, 3))


@pytest.mark.parametrize("answer", ["this is not json", RuntimeError("gone")],
                         ids=["unparsable", "raised"])
def test_a_vote_replaces_the_even_fallback_and_it_stays_marked(answer):
    story = dress(DressClient(answer, votes=votes(2, 1, 0, 0)))
    # The guard plays [0, 0, 0, 0]; every photograph is then shown, and the one repeat
    # stays on photograph 0, the one the passages were matched to (TECH-86).
    assert [photo for photo, _ in story.script] == [0, 0, 1, 2]
    assert story.matched is False


def test_no_vote_leaves_the_even_fallback_marked():
    story = dress(DressClient("this is not json"))
    assert [photo for photo, _ in story.script] == [0, 0, 1, 2]
    assert story.matched is False
    assert story.memory_order == "kept"


def test_cancel_stops_the_photograph_calls_that_are_left():
    class Counting:
        calls = 0

        def text_complete(self, *_args, **_kwargs):
            self.calls += 1
            return '{"photo": 2}'

    client = Counting()
    told = Story(narration="a b c", cards=(), music_prompt="",
                 script=((0, "a"), (0, "b"), (0, "c")))

    matched = match_photographs(client, "m", told, ["one", "two"], 2, None,
                                lambda: client.calls >= 1)

    assert client.calls == 1
    assert matched.votes == (1, None, None)
    assert [index for index, _text in matched.script] == [0, 0, 1]


FIRST_DATE, LAST_DATE = "2019-06-01", "2024-08-15"


REVIEW_PROBLEM = "Сюжет обрывается на середине"


ENGLISH_STORY = (
    "We walked the old streets until late and laughed the whole way. "
    "Nobody wanted the evening to end at all."
)


GOOD_TAIL = "Потом мы долго шли домой по тихим улицам и почти не говорили."


FACT = "Три друга стоят у фонтана на площади"


ONE_DAY_SHOTS = {1: "2025-07-12T11:00:00", 2: "2025-07-12T12:00:00", 3: "2025-07-12T13:00:00"}


def years_span() -> str:
    return span([sig(1, f"{FIRST_DATE}T10:00:00"), sig(2, f"{LAST_DATE}T18:00:00")])


def tell(client: StoryClient, *, span_text: str = "", photos: int = 2):
    return write_story(
        client,
        "gemma",
        title="Вечер",
        description="Тёплый вечер.",
        edit=edit_of(photos),
        language="ru",
        span=span_text,
        photos=[f"{FACT} {pid}" for pid in range(1, photos + 1)],
    )


def test_a_sentence_repeating_a_run_of_words_is_a_problem():
    assert story_problems(REPEATED_RUN, "ru")


@pytest.mark.parametrize(
    ("text", "language"),
    [
        pytest.param("Рядом с кем-то, а РЯДОМ С КЕМ-ТО!", "ru", id="case-and-punctuation"),
        pytest.param("We sat by the fire and by the fire we stayed.", "en", id="english"),
    ],
)
def test_a_repeated_run_is_found_whatever_its_case_and_punctuation(text, language):
    assert story_problems(text, language)


def test_a_story_with_a_repeated_run_is_rewritten_from_the_draft_and_its_problems():
    client = StoryClient(prose=BAD_PROSE)

    story = tell(client)

    rewrites = client.staged("rewrite")
    assert len(rewrites) == 1
    assert REPEATED_RUN in rewrites[0]
    assert story.review and story.review[0]
    assert all(problem in rewrites[0] for problem in story.review[0])
    assert "Денис рассказывал истории" in story.narration
    assert "рядом с кем-то, а рядом с кем-то" not in story.narration


def test_a_problem_the_review_call_finds_is_rewritten():
    client = StoryClient(
        reviews=(
            json.dumps({"ok": False, "problems": [REVIEW_PROBLEM]}, ensure_ascii=False),
            REVIEW_OK,
        )
    )

    story = tell(client)

    assert len(client.staged("review")) >= 1
    rewrites = client.staged("rewrite")
    assert len(rewrites) == 1
    assert REVIEW_PROBLEM in rewrites[0]
    assert "Мы приехали в Тбилиси" in rewrites[0]
    assert "Денис рассказывал истории" in story.narration


def test_a_story_is_rewritten_at_most_twice():
    client = StoryClient(
        prose=BAD_PROSE, rewrites=(json.dumps({"story": BAD_PROSE}, ensure_ascii=False),)
    )

    story = tell(client)

    assert MAX_REWRITES == 2
    assert len(client.staged("rewrite")) == MAX_REWRITES
    assert story.narration


def test_one_review_call_reads_the_story_with_its_facts():
    client = StoryClient()

    tell(client)

    reviews = client.staged("review")
    assert len(reviews) == 1
    assert "Мы приехали в Тбилиси" in reviews[0]
    assert FACT in reviews[0]


def test_the_film_records_the_story_check(conn, tmp_path):
    group = add_memory(conn, ONE_DAY_SHOTS)

    result = build_presentation(conn, FakeModels(), LocalStorage(tmp_path / "audio"), OWNER, group)

    assert "review" in result.decisions["story"]


def test_a_story_the_review_finds_no_problem_in_is_kept():
    client = StoryClient()

    story = tell(client)

    assert client.staged("review")
    assert client.staged("rewrite") == []
    assert "Мы приехали в Тбилиси" in story.narration


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("the server went away"), id="raised"),
        pytest.param("this is not json", id="unparsable"),
        pytest.param('{"problems": "none"}', id="wrong-shape"),
    ],
)
def test_a_failed_or_unusable_review_is_no_problem(reply):
    client = StoryClient(reviews=(reply,))

    story = tell(client)

    assert client.staged("review")
    assert client.staged("rewrite") == []
    assert "Мы приехали в Тбилиси" in story.narration


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(RuntimeError("the server went away"), id="raised"),
        pytest.param(json.dumps({"story": ""}), id="empty"),
        pytest.param(json.dumps({"story": ENGLISH_STORY}), id="wrong-language"),
        pytest.param("this is not json", id="unparsable"),
    ],
)
def test_a_failed_rewrite_keeps_the_draft(reply):
    client = StoryClient(prose=BAD_PROSE, rewrites=(reply,))

    story = tell(client)

    assert client.staged("rewrite")
    assert "Мы гуляли допоздна" in story.narration
    assert "We walked the old streets" not in story.narration


def test_a_follow_up_sentence_with_a_repeated_run_is_dropped():
    client = StoryClient(prose="Мы приехали.", extra=f"{REPEATED_RUN} {GOOD_TAIL}")

    story = tell(client, photos=5)

    assert client.staged("expand")
    assert "рядом с кем-то, а рядом с кем-то" not in story.narration
    assert GOOD_TAIL in story.narration


def test_a_follow_up_one_day_claim_in_a_longer_film_is_dropped():
    client = StoryClient(prose="Мы приехали.", extra=f"{ONE_DAY_CLAIM} {GOOD_TAIL}")

    story = tell(client, span_text=years_span(), photos=5)

    assert client.staged("expand")
    assert "В конце этого дня" not in story.narration
    assert GOOD_TAIL in story.narration


@pytest.mark.parametrize(
    ("text", "language"),
    [
        pytest.param(ONE_DAY_CLAIM, "ru", id="v-konce-etogo-dnya"),
        pytest.param("В тот день мы смеялись до слёз.", "ru", id="v-tot-den"),
        pytest.param("At the end of this day I understood him.", "en", id="this-day"),
        pytest.param("That day we laughed until we cried.", "en", id="that-day"),
        pytest.param("It was one day I will never forget.", "en", id="one-day"),
        pytest.param("Today we laughed until we cried.", "en", id="today"),
    ],
)
def test_a_one_day_claim_in_a_longer_film_is_a_problem(text, language):
    assert story_problems(text, language, span=years_span())


def test_a_one_day_claim_in_a_longer_film_is_rewritten():
    client = StoryClient(prose=ONE_DAY_PROSE)

    tell(client, span_text=years_span())

    rewrites = client.staged("rewrite")
    assert rewrites
    assert ONE_DAY_CLAIM in rewrites[0]


def test_the_review_is_shown_the_time_span():
    client = StoryClient()

    tell(client, span_text=years_span())

    reviews = client.staged("review")
    assert reviews
    assert FIRST_DATE in reviews[0] and LAST_DATE in reviews[0]


FIRST_DATE_time, MIDDLE_DATE, LAST_DATE_time = "2019-06-01", "2021-01-09", "2024-08-15"


YEARS = {1: f"{FIRST_DATE_time}T10:00:00", 2: f"{MIDDLE_DATE}T12:00:00", 3: f"{LAST_DATE_time}T18:00:00"}


UNDATED = {1: None, 2: None, 3: None}


ONE_DAY_WORDS = (
    "one day's photographs",
    "WHAT THE DAY WAS",
    "in the order of the day",
    "одного дня",
    "ЧТО ЭТО ЗА ДЕНЬ",
    "по порядку дня",
)


EXPAND_ONE_DAY_WORDS = ("a film about this day", "про этот день", "ABOUT THE DAY", "ПРО ЭТОТ ДЕНЬ")


@pytest.fixture
def audio(tmp_path):
    return LocalStorage(tmp_path / "audio")


def test_the_span_of_photographs_over_years_names_the_first_and_last_date():
    text = span([sig(1, YEARS[1]), sig(2, YEARS[2]), sig(3, YEARS[3])])

    assert FIRST_DATE_time in text and LAST_DATE_time in text


def test_undated_photographs_have_a_span():
    assert span([sig(1), sig(2)]) != ""


def test_a_dated_photograph_line_starts_with_its_date():
    assert sig(1, YEARS[1]).story_line(dated=True).startswith(FIRST_DATE_time)


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_film_over_years_is_never_told_as_one_day(conn, audio, language):
    group = add_memory(conn, YEARS)
    models = SpanModels()

    build_presentation(conn, models, audio, OWNER, group, language=language)

    prompt = told_span(models)
    assert not [words for words in ONE_DAY_WORDS if words in prompt]
    assert FIRST_DATE_time in prompt and LAST_DATE_time in prompt
    assert photo_line(prompt, 1).startswith(f"1. {FIRST_DATE_time}")
    assert photo_line(prompt, 3).startswith(f"3. {LAST_DATE_time}")


def test_an_undated_film_is_never_told_as_one_day(conn, audio):
    group = add_memory(conn, UNDATED)
    models = SpanModels()

    build_presentation(conn, models, audio, OWNER, group)

    prompt = told_span(models)
    assert not [mark for mark in ONE_DAY_TELL_MARKS if mark in prompt]


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_follow_up_of_a_film_over_years_is_not_about_one_day(language):
    client = StoryClient(prose="Мы приехали." if language == "ru" else "We arrived.")
    years = span([sig(1, YEARS[1]), sig(3, YEARS[3])])

    write_story(
        client, "gemma", title="T", description="D", edit=edit_of(5), language=language, span=years
    )

    expands = client.staged("expand")
    assert expands
    assert not [words for words in EXPAND_ONE_DAY_WORDS if words in expands[0]]
    assert FIRST_DATE_time in expands[0] and LAST_DATE_time in expands[0]


RANDOM_SEED = 86


RANDOM_FILMS = 300


class Voting:
    """The matching model: answers each call with the next 0-based vote as its 1-based
    number, or the next raw reply, or raises the next exception; "{}" when none is left."""

    def __init__(self, answers=()) -> None:
        self.answers = list(answers)
        self.calls = 0

    def text_complete(self, *_args, **_kwargs):
        self.calls += 1
        answer = self.answers.pop(0) if self.answers else "{}"
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"photo": answer + 1}) if isinstance(answer, int) else answer


def texts(count: int) -> list[str]:
    return [f"Photo {number}" for number in range(1, count + 1)]


def came_with(photos: list[int]) -> Story:
    told = [f"Passage {at}." for at in range(1, len(photos) + 1)]
    return Story(
        narration=" ".join(told), cards=(), music_prompt="", script=tuple(zip(photos, told))
    )


def shown(story: Story) -> list[int]:
    return [photo for photo, _text in story.script]


def matched(votes: list, photo_count: int, stage_2: list[int] | None = None, **kw) -> Story:
    story = came_with(stage_2 if stage_2 is not None else [0] * len(votes))
    return match_photographs(
        Voting(votes), "gemma", story, texts(photo_count), photo_count, None, **kw
    )


def test_passages_that_all_match_one_photograph_move_on_through_the_rest():
    assert shown(matched([0, 0, 0, 0], 4)) == [0, 1, 2, 3]


def test_a_held_return_shows_the_next_unshown_photograph():
    story = matched([0, 1, 0, 3], 4)

    assert shown(story) == [0, 1, 2, 3]
    assert [text for _, text in story.script] == [f"Passage {at}." for at in range(1, 5)]


def test_repeats_before_a_later_match_take_every_unshown_photograph():
    assert shown(matched([0, 0, 0, 2], 4)) == [0, 1, 2, 3]


def test_a_repeat_takes_an_earlier_unshown_photograph_when_none_comes_later():
    assert shown(matched([1, 1, 1], 3)) == [0, 1, 2]


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("this is not json", id="unparsable"),
        pytest.param('{"photo": 9}', id="out-of-range"),
        pytest.param('{"photo": 0}', id="zero"),
        pytest.param('{"photo": "x"}', id="not-a-number"),
        pytest.param(RuntimeError("the server went away"), id="raised"),
    ],
)
def test_an_unusable_or_failed_match_still_moves_on_instead_of_repeating(reply):
    assert shown(matched([reply, reply, reply], 3, stage_2=[0, 0, 0])) == [0, 1, 2]


def test_a_cancelled_match_still_moves_on_instead_of_repeating():
    model = Voting()

    story = match_photographs(
        model, "gemma", came_with([0, 0, 0]), texts(3), 3, None, cancelled=lambda: True
    )

    assert model.calls == 0
    assert shown(story) == [0, 1, 2]


def test_a_film_never_goes_back_and_shows_as_many_photographs_as_time_order_allows():
    generator = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_FILMS):
        photo_count = generator.randrange(2, 7)
        votes = [generator.randrange(photo_count) for _ in range(generator.randrange(2, 9))]

        photos = shown(matched(votes, photo_count))

        case = (votes, photo_count, photos)
        assert len(photos) == len(votes), case
        assert all(a <= b for a, b in pairwise(photos)), case
        assert all(0 <= photo < photo_count for photo in photos), case
        assert len(set(photos)) == min(len(votes), photo_count), case


def test_a_run_of_repeats_moves_on_up_to_the_next_kept_match():
    assert shown(matched([0, 3, 0, 0, 4], 6)) == [0, 1, 2, 3, 4]


IDEA = "grandma's 80th birthday, make it funny, jazz piano"


RU_IDEA = "юбилей бабушки, пусть будет смешно"


BRACED_IDEA = "Anna {title} {0} {notes}"


MUSIC_ASKED = "Upbeat jazz piano trio, playful and bright."


BLOCK_WORDS = ("plot", "angle", "tone")


PROSE_idea = {
    "ru": ("Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
           "Было очень холодно, но город казался невероятно красивым. "
           "Мы гуляли допоздна и вернулись домой совершенно счастливыми."),
    "en": ("We got into Tbilisi late in the evening and went straight out. "
           "It was bitterly cold, and the whole city looked beautiful. "
           "We walked until midnight and came home very happy."),
}


DRESSED = {
    "script": [{"sentence": 1, "shot": 1, "voice": ""},
               {"sentence": 2, "shot": 2, "voice": ""},
               {"sentence": 3, "shot": 1, "voice": ""}],
    "narration": "",
    "narrator": "xenia",
    "cards": [{"sentence": 1, "text": "Golden light"}],
    "music_prompt": "warm ambient drone",
}


class FakeClient_idea:
    """Answers every stage with a fixed reply and records each prompt and schema."""

    def __init__(self, prose: str, dressed: dict) -> None:
        self.prose = prose
        self.dressed = dressed
        self.calls: list[tuple[str, str, dict | None]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt, json_schema))
        if which in ("tell", "translate"):
            return json.dumps({"story": self.prose})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return json.dumps(self.dressed)

    def prompt_of(self, which: str) -> str:
        found = [prompt for name, prompt, _ in self.calls if name == which]
        assert found, f"no {which} call was made: {[name for name, _, _ in self.calls]}"
        return found[0]

    def schema_of(self, which: str) -> dict:
        found = [schema for name, _, schema in self.calls if name == which and schema]
        assert found, f"no {which} call carried a schema"
        return found[0]


def sig_idea(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT = direct([sig_idea(1), sig_idea(2)])


def run(idea: str = "", language: str = "en", dressed: dict | None = None):
    client = FakeClient_idea(PROSE_idea.get(language, PROSE_idea["en"]), dressed or DRESSED)
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT,
                        language=language, idea=idea)
    return client, story


def block_words(prompt: str) -> set[str]:
    return {word for word in BLOCK_WORDS
            if re.search(rf"\b{word}\b", prompt, re.IGNORECASE)}


def test_the_telling_prompt_carries_the_idea_as_the_plot_angle_and_tone():
    client, _ = run(IDEA)
    prompt = client.prompt_of("tell")
    assert IDEA in prompt
    assert block_words(prompt) == set(BLOCK_WORDS)


def test_the_dressing_prompt_carries_the_idea_as_the_plot_angle_and_tone():
    client, _ = run(IDEA)
    prompt = client.prompt_of("dress")
    assert IDEA in prompt
    assert block_words(prompt) == set(BLOCK_WORDS)


def test_the_idea_block_is_there_only_when_there_is_an_idea():
    with_idea, _ = run(IDEA)
    without, _ = run("")
    for which in ("tell", "dress"):
        assert block_words(with_idea.prompt_of(which)) == set(BLOCK_WORDS), which
        assert block_words(without.prompt_of(which)) == set(), which


def test_the_russian_telling_prompt_carries_the_idea():
    client, story = run(RU_IDEA, language="ru")
    assert RU_IDEA in client.prompt_of("tell")
    assert RU_IDEA in client.prompt_of("dress")
    assert story.narration


def test_an_idea_with_braces_is_carried_as_written():
    client, story = run(BRACED_IDEA)
    assert BRACED_IDEA in client.prompt_of("tell")
    assert BRACED_IDEA in client.prompt_of("dress")
    assert story.narration


def test_the_dressing_answer_asks_for_music_asked():
    client, _ = run(IDEA)
    assert "music_asked" in client.prompt_of("dress")
    assert "music_asked" in client.schema_of("dress").get("properties", {})


def test_music_asked_is_read_from_the_dressing_answer():
    _, story = run(IDEA, dressed=DRESSED | {"music_asked": MUSIC_ASKED})
    assert story.music_asked == MUSIC_ASKED
    assert story.music_prompt == "warm ambient drone"


CONTEXT = 4096


SMALL_CONTEXT = 2048


ANSWER_ROOM = 2000 + 256


CHARS_PER_TOKEN = 3


CLIP = "…"


FLOOR_CHARS = 70


PROSE_fit = ("Мы собрались у бабушки рано утром и долго накрывали большой стол. "
         "Она смеялась над каждым тостом и вспоминала, как танцевала в молодости. "
         "Вечером мы пели её любимые песни и разошлись совершенно счастливыми.")


DRESSED_fit = {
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


class FakeClient_fit:
    """Answers every stage with a fixed reply and records each prompt. It has no token
    count, as a backend with no `/tokenize`."""

    def __init__(self, tell_answer: str | None = None) -> None:
        self.tell_answer = tell_answer or json.dumps({"story": PROSE_fit})
        self.calls: list[tuple[str, str]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt))
        if which == "tell":
            return self.tell_answer
        if which == "translate":
            return json.dumps({"story": PROSE_fit})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return json.dumps(DRESSED_fit)

    def prompts_of(self, which: str) -> list[str]:
        return [prompt for name, prompt in self.calls if name == which]

    def tell_prompt(self) -> str:
        found = self.prompts_of("tell")
        assert found, f"no tell call was made: {[name for name, _ in self.calls]}"
        return found[0]


class DoubleCountingClient(FakeClient_fit):
    """A server whose tokenizer counts twice the character estimate."""

    def text_tokens(self, text: str) -> int:
        return 2 * len(text) // CHARS_PER_TOKEN


class SilentCountingClient(FakeClient_fit):
    def text_tokens(self, text: str) -> int | None:
        return None


class FailingCountingClient(FakeClient_fit):
    def text_tokens(self, text: str) -> int | None:
        raise httpx.ConnectError("models service is down")


def sig_fit(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT_fit = direct([sig_fit(1), sig_fit(2), sig_fit(3)])


def tell_fit(client: FakeClient_fit, *, context_tokens: int | None, title: str = TITLE,
         description: str = DESCRIPTION, idea: str = SHORT_IDEA,
         photos: list[str] | None = None, notes: str = NOTES):
    return write_story(client, "gemma", title=title, description=description, edit=EDIT_fit,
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


def test_a_long_russian_idea_gives_a_telling_prompt_that_fits_the_context():
    client = FakeClient_fit()

    tell_fit(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT


def test_a_long_idea_with_long_notes_still_fits_by_cutting_the_idea():
    client = FakeClient_fit()

    tell_fit(client, context_tokens=CONTEXT, idea=LONG_IDEA, notes=LONG_NOTES)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert_whole(prompt, LONG_NOTES.strip())


def test_a_memory_that_fits_is_told_whole_while_an_overflowing_idea_is_cut():
    fits = FakeClient_fit()
    overflows = FakeClient_fit()

    tell_fit(fits, context_tokens=CONTEXT)
    tell_fit(overflows, context_tokens=CONTEXT, idea=LONG_IDEA)

    told = fits.tell_prompt()
    for text in (TITLE, DESCRIPTION, SHORT_IDEA, NOTES.strip(), *PHOTOS):
        assert_whole(told, text)
    for number, text in enumerate(PHOTOS, 1):
        assert f"{number}. {text}" in told
    assert_clipped(overflows.tell_prompt(), LONG_IDEA)


def test_an_unknown_context_never_cuts_the_idea_a_known_one_does():
    unknown = FakeClient_fit()
    known = FakeClient_fit()

    tell_fit(unknown, context_tokens=None, idea=LONG_IDEA)
    tell_fit(known, context_tokens=CONTEXT, idea=LONG_IDEA)

    assert_whole(unknown.tell_prompt(), LONG_IDEA)
    assert_clipped(known.tell_prompt(), LONG_IDEA)


def test_the_cut_clips_the_long_idea_and_keeps_short_texts_title_and_notes_whole():
    client = FakeClient_fit()

    tell_fit(client, context_tokens=CONTEXT, title=LONG_TITLE, idea=LONG_IDEA,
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
    client = FakeClient_fit()
    photos = [PHOTOS[0], LONG_PHOTO, PHOTOS[2]]

    tell_fit(client, context_tokens=CONTEXT, description=LONG_DESCRIPTION, idea=LONG_IDEA,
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


def test_the_prompt_is_cut_until_the_servers_own_count_fits():
    client = DoubleCountingClient()

    story = tell_fit(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert client.text_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert_clipped(prompt, LONG_IDEA)
    assert story.narration


@pytest.mark.parametrize(
    "client_type",
    [
        pytest.param(FakeClient_fit, id="no-count"),
        pytest.param(SilentCountingClient, id="count-none"),
        pytest.param(FailingCountingClient, id="count-raises"),
    ],
)
def test_without_a_server_count_the_estimate_fits_the_prompt(client_type):
    client = client_type()

    story = tell_fit(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    prompt = client.tell_prompt()
    assert estimated_tokens(prompt) + ANSWER_ROOM <= CONTEXT
    assert story.narration


def assert_one_line_names_the_context(caplog: pytest.LogCaptureFixture, context: int):
    named = [record for record in error_records(caplog)
             if str(context) in re.findall(r"\d+", record.getMessage())]
    assert len(named) == 1, [record.getMessage() for record in error_records(caplog)]
    numbers = [int(n) for n in re.findall(r"\d+", named[0].getMessage())]
    assert any(n not in (context, 0) for n in numbers), named[0].getMessage()


def test_a_context_with_no_room_for_the_answer_sends_no_telling_call(caplog):
    client = FakeClient_fit()

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell_fit(client, context_tokens=SMALL_CONTEXT)

    assert client.prompts_of("tell") == []
    assert story.narration == ""
    assert_one_line_names_the_context(caplog, SMALL_CONTEXT)


def test_notes_alone_over_the_room_send_no_telling_call(caplog):
    client = FakeClient_fit()
    notes = LONG_NOTES * 3

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell_fit(client, context_tokens=CONTEXT, notes=notes)

    assert client.prompts_of("tell") == []
    assert story.narration == ""
    assert_one_line_names_the_context(caplog, CONTEXT)


@pytest.mark.parametrize("answer", TRUNCATED_ANSWERS.values(), ids=TRUNCATED_ANSWERS.keys())
def test_an_incomplete_telling_answer_is_logged_without_a_traceback(caplog, answer):
    client = FakeClient_fit(tell_answer=answer)

    with caplog.at_level(logging.ERROR, logger="feed.story"):
        story = tell_fit(client, context_tokens=CONTEXT)

    errors = error_records(caplog)
    incomplete = [record for record in errors
                  if any(word in record.getMessage().lower()
                         for word in ("incomplete", "cut", "truncat"))]
    assert len(incomplete) == 1, [record.getMessage() for record in errors]
    assert all(record.exc_info is None for record in errors)
    assert story.narration == ""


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


class QuarterCountingClient(FakeClient_fit):
    """A server whose tokenizer counts one token per four characters."""

    def text_tokens(self, text: str) -> int:
        return -(-len(text) // 4)


class MixedCountingClient(FakeClient_fit):
    """A server that counts as gemma was measured: ~3.15 characters per token for
    Russian, ~4.02 for English (PLAN.md, measurements)."""

    def text_tokens(self, text: str) -> int:
        cyrillic = sum(1 for char in text if "\u0400" <= char <= "\u04ff")
        return math.ceil(cyrillic / 3.15 + (len(text) - cyrillic) / 4.02)


def dress_fit(client: FakeClient_fit, *, context_tokens: int, speakers: str):
    return write_story(
        client, "gemma", title=TITLE, description=DESCRIPTION, edit=EDIT_fit, language="ru",
        shots=AUTOMATIC_BRIEFS, photos=PHOTOS, notes=NOTES, idea=SHORT_IDEA,
        speakers=speakers, context_tokens=context_tokens)


def test_the_dressing_prompt_with_a_long_idea_fits_by_the_servers_count():
    client = QuarterCountingClient()

    tell_fit(client, context_tokens=CONTEXT, idea=LONG_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    for prompt in dressing:
        assert client.text_tokens(prompt) + DRESS_ANSWER_FLOOR <= CONTEXT


def test_the_dressing_prompt_with_a_long_idea_fits_by_the_estimate_without_a_count():
    client = FakeClient_fit()

    tell_fit(client, context_tokens=WIDE_CONTEXT, idea=HUGE_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    for prompt in dressing:
        assert estimated_tokens(prompt) + DRESS_ANSWER_FLOOR <= WIDE_CONTEXT


def test_no_dressing_call_is_sent_when_its_prompt_cannot_fit():
    client = QuarterCountingClient()

    story = dress_fit(client, context_tokens=CONTEXT, speakers=OVERFULL_CAST)

    assert client.prompts_of("tell"), [name for name, _ in client.calls]
    assert client.prompts_of("dress") == []
    assert story.narration


def test_an_ordinary_automatic_memory_is_dressed_and_an_overfull_one_is_not():
    from feed.voice import automatic_for_prompt

    ordinary = MixedCountingClient(tell_answer=json.dumps({"story": " ".join(LONG_PASSAGES)}))
    overfull = MixedCountingClient(tell_answer=json.dumps({"story": " ".join(LONG_PASSAGES)}))

    dressed = dress_fit(ordinary, context_tokens=CONTEXT, speakers=automatic_for_prompt("ru", []))
    dress_fit(overfull, context_tokens=CONTEXT, speakers=OVERFULL_CAST)

    assert ordinary.prompts_of("dress"), [name for name, _ in ordinary.calls]
    assert dressed.narrator == DRESSED_fit["narrator"]
    assert overfull.prompts_of("dress") == []


@pytest.mark.parametrize(
    "client_type",
    [
        pytest.param(FailingCountingClient, id="count-raises"),
        pytest.param(SilentCountingClient, id="count-none"),
    ],
)
def test_a_short_memory_is_still_dressed_when_the_server_cannot_count(client_type):
    client = client_type()

    story = tell_fit(client, context_tokens=CONTEXT)

    assert client.prompts_of("dress"), [name for name, _ in client.calls]
    assert story.narrator == DRESSED_fit["narrator"]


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

    tell_fit(client, context_tokens=CONTEXT, idea=MUSIC_IDEA)

    dressing = client.prompts_of("dress")
    assert dressing, [name for name, _ in client.calls]
    assert_whole(dressing[0], MUSIC_IDEA)
    for passage in LONG_PASSAGES:
        assert_whole(dressing[0], passage)


FIRST_PERSON = {"en": "in the first person", "ru": "от первого лица"}


THIRD_PERSON = {"en": "third person", "ru": "третьем лице"}


TELLER = {"en": "Anna", "ru": "Аня"}


PROSE_teller = {
    "ru": ("Мы приехали в Тбилиси поздним ветреным вечером и сразу пошли гулять. "
           "Было очень холодно, но город казался невероятно красивым. "
           "Мы гуляли допоздна и вернулись домой совершенно счастливыми."),
    "en": ("We got into Tbilisi late in the evening and went straight out. "
           "It was bitterly cold, and the whole city looked beautiful. "
           "We walked until midnight and came home very happy."),
}


SHORT_PROSE_teller = {"ru": "Было темно.", "en": "It was dark."}


EN_NOTE = "  [at 0:14, about 66% of the way through] her eyes were red in the mirror"


class FakeClient_teller:
    """Answers every stage with a fixed reply and records each prompt."""

    def __init__(self, prose: str) -> None:
        self.prose = prose
        self.calls: list[tuple[str, str]] = []

    def text_complete(self, model, messages, *, json_schema=None, **kw):
        prompt = messages[-1]["content"]
        which = stage(prompt)
        self.calls.append((which, prompt))
        if which in ("tell", "translate"):
            return json.dumps({"story": self.prose})
        if which == "expand":
            return json.dumps({"story": ""})
        if which == "weave":
            return json.dumps({"text": ""})
        if which == "match":
            return "{}"
        return GOOD

    def prompt_of(self, which: str) -> str:
        found = [prompt for name, prompt in self.calls if name == which]
        assert found, f"no {which} call was made: {[name for name, _ in self.calls]}"
        return found[0]


def sig_teller(pid: int) -> ShotSignal:
    return ShotSignal(photo_id=pid, width=4000, height=3000, shot_at=None,
                      caption=f"caption {pid}", description=f"a full description {pid}",
                      place=None, tags={}, scores={}, vector=None)


EDIT_teller = direct([sig_teller(1), sig_teller(2)])


def tell_prompt(language: str, teller: str = "") -> str:
    client = FakeClient_teller(PROSE_teller.get(language, PROSE_teller["en"]))
    write_story(client, "gemma", title="T", description="D", edit=EDIT_teller,
                language=language, teller=teller)
    return client.prompt_of("tell")


def expand_prompt(language: str, teller: str = "") -> str:
    client = FakeClient_teller(SHORT_PROSE_teller[language])
    write_story(client, "gemma", title="T", description="D", edit=EDIT_teller,
                language=language, photos=["Two friends by the sea."], teller=teller)
    return client.prompt_of("expand")


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_story_instruction_asks_for_the_first_person(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    assert "SOMEONE ELSE'S" not in prompt
    assert "ЧУЖОЕ" not in prompt


def test_a_language_without_its_own_instruction_gets_the_first_person_default():
    prompt = tell_prompt("de")
    assert "WHAT THE DAY WAS" in prompt
    assert FIRST_PERSON["en"] in prompt
    assert "SOMEONE ELSE'S" not in prompt


@pytest.mark.parametrize("language", ["en", "ru"])
def test_a_teller_is_named_and_never_spoken_of_in_the_third_person(language):
    prompt = tell_prompt(language, teller=TELLER[language])
    assert TELLER[language] in prompt
    assert THIRD_PERSON[language] in prompt
    assert FIRST_PERSON[language] in prompt


@pytest.mark.parametrize("language", ["en", "ru"])
def test_without_a_teller_the_first_person_stays_unnamed(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    assert THIRD_PERSON[language] not in prompt


def test_a_teller_name_with_braces_is_carried_as_written():
    client = FakeClient_teller(PROSE_teller["en"])
    story = write_story(client, "gemma", title="T", description="D", edit=EDIT_teller,
                        language="en", teller="Anna {title} {0}")
    assert "Anna {title} {0}" in client.prompt_of("tell")
    assert story.narration


@pytest.mark.parametrize("language", ["en", "ru"])
def test_write_more_continues_in_the_tellers_first_person(language):
    prompt = expand_prompt(language, teller=TELLER[language])
    assert FIRST_PERSON[language] in prompt
    assert TELLER[language] in prompt


@pytest.mark.parametrize("language", ["en", "ru"])
def test_write_more_without_a_teller_still_asks_for_the_first_person(language):
    prompt = expand_prompt(language)
    assert FIRST_PERSON[language] in prompt


def test_the_english_note_rewrite_asks_for_the_first_person():
    client = FakeClient_teller(PROSE_teller["en"])
    write_story(client, "gemma", title="T", description="D", edit=EDIT_teller, language="en",
                notes=EN_NOTE)
    assert FIRST_PERSON["en"] in client.prompt_of("weave")


KEPT_RULES = {
    "en": ("a beginning, a middle and an end", "not photo captions",
           "never describe the frames", "never recite the labels",
           "add nothing that is not here"),
    "ru": ("рассказ, а не подписи к фото", "начало, середина и конец",
           "не описывай кадры", "не перечисляй метки", "не добавляй того, чего здесь нет"),
}


@pytest.mark.parametrize("language", ["en", "ru"])
def test_the_first_person_instruction_keeps_the_story_rules(language):
    prompt = tell_prompt(language)
    assert FIRST_PERSON[language] in prompt
    folded = prompt.casefold()
    for rule in KEPT_RULES[language]:
        assert rule in folded, rule


def test_the_russian_instruction_with_a_teller_keeps_the_rules_and_no_english_word():
    prompt = tell_prompt("ru", teller=TELLER["ru"])
    assert FIRST_PERSON["ru"] in prompt and TELLER["ru"] in prompt
    folded = prompt.casefold()
    for rule in KEPT_RULES["ru"]:
        assert rule in folded, rule
    assert "photograph" not in folded


OWNER_order = 1


SIGNATURE = "sig"


ELEVEN = "2025-07-12T11:00:00"


NOON = "2025-07-12T12:00:00"


ONE_PM = "2025-07-12T13:00:00"


TAKEN_AT = {1: ELEVEN, 2: NOON, 3: ONE_PM}


ELEVEN_LINE = "2025-07-12 11:00"


ONE_PM_LINE = "2025-07-12 13:00"


TIMES = [ELEVEN_LINE, "", ONE_PM_LINE]


PHOTO_LINES = ["A boat at the jetty", "Gulls over the water", "A cold sunset"]


TELL_RULE_EN = "TELL IT IN THIS ORDER"


TELL_RULE_RU = "РАССКАЗЫВАЙ В ЭТОМ ПОРЯДКЕ"


def _photo(conn, photo_id: int, shot_at: str | None) -> None:
    add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}", thumb_key=f"{photo_id}.jpg",
              width=4000, height=3000, ai_title=f"caption {photo_id}", shot_at=shot_at)


def _memory(conn, stored: list[int]) -> int:
    replace_memories(conn, OWNER_order, [Memory("Beach day", "Warm.", stored, SIGNATURE)])
    return conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]


def _tribute(conn, stored: list[int]) -> int:
    anna = add_person(conn, name="Anna")
    return add_tribute(conn, OWNER_order, Memory("Anna's day", "Cake.", stored, SIGNATURE,
                                           kind="tribute", person_id=anna, person_name="Anna"))


def _read_ids(conn, group_id: int) -> list[int]:
    return [signal.photo_id for signal in read_signals(conn, group_id)]


def _numbered(prompt: str, number: int) -> str:
    lines = [line for line in prompt.splitlines() if line.startswith(f"{number}. ")]
    assert len(lines) == 1, (number, prompt)
    return lines[0]


def test_a_memory_film_reads_its_photos_oldest_first(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    group_id = _memory(conn, [3, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3]


def test_undated_photos_come_after_the_dated_ones_in_stored_order(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    _photo(conn, 4, None)
    _photo(conn, 5, None)
    group_id = _memory(conn, [5, 3, 4, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3, 5, 4]


def test_photos_taken_at_the_same_time_keep_the_stored_order(conn):
    _photo(conn, 1, NOON)
    _photo(conn, 2, NOON)
    _photo(conn, 3, ELEVEN)
    group_id = _memory(conn, [2, 3, 1])

    assert _read_ids(conn, group_id) == [3, 2, 1]


def test_a_tribute_film_reads_its_photos_oldest_first(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    group_id = _tribute(conn, [3, 1, 2])

    assert _read_ids(conn, group_id) == [1, 2, 3]


def test_an_undated_tribute_photo_comes_last(conn):
    for photo_id, shot_at in TAKEN_AT.items():
        _photo(conn, photo_id, shot_at)
    _photo(conn, 4, None)
    group_id = _tribute(conn, [4, 2, 3, 1])

    assert _read_ids(conn, group_id) == [1, 2, 3, 4]


def test_a_shot_says_when_it_was_taken_to_the_minute():
    shot = ShotSignal(photo_id=1, width=4000, height=3000, shot_at="2025-07-12T13:05:42",
                      caption="c", description="d", place=None, tags={}, scores={},
                      vector=None)

    assert shot.taken() == "2025-07-12 13:05"


def test_the_english_story_prompt_dates_each_line_and_asks_for_that_order():
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="en",
                photos=PHOTO_LINES, times=TIMES)

    told = client.prompt_of("tell")
    assert _numbered(told, 1) == f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}"
    assert _numbered(told, 2) == f"2. {PHOTO_LINES[1]}"
    assert _numbered(told, 3) == f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}"
    assert TELL_RULE_EN in told


def test_the_russian_story_prompt_dates_each_line_and_asks_for_that_order():
    client = FakeClient(GOOD, prose=PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="ru",
                photos=PHOTO_LINES, times=TIMES)

    told = client.prompt_of("tell")
    assert _numbered(told, 1) == f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}"
    assert _numbered(told, 2) == f"2. {PHOTO_LINES[1]}"
    assert _numbered(told, 3) == f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}"
    assert TELL_RULE_RU in told


def test_a_line_cut_to_fit_the_context_keeps_its_time():
    long_lines = [f"{text} " + "and the water was very still that day " * 80
                  for text in PHOTO_LINES]
    client = FakeClient(GOOD, prose=ENGLISH_PROSE)

    write_story(client, "gemma", title="T", description="D", edit=EDIT3, language="en",
                photos=long_lines, times=TIMES, context_tokens=RESERVED_TOKENS + 1500)

    told = client.prompt_of("tell")
    first, second, third = (_numbered(told, n) for n in (1, 2, 3))
    assert len(first) < len(long_lines[0])
    assert first.endswith(f"… · {ELEVEN_LINE}")
    assert second.endswith("…")
    assert third.endswith(f"… · {ONE_PM_LINE}")


def test_the_extension_call_sees_the_same_dated_lines():
    client = FakeClient(GOOD, prose="We arrived.",
                        extra="Then we went out. The evening ended quietly.")

    write_story(client, "gemma", title="T", description="D",
                edit=direct([sig(i) for i in range(1, 6)]), language="en",
                photos=PHOTO_LINES, times=TIMES)

    extend = client.prompt_of("expand")
    assert f"1. {PHOTO_LINES[0]} · {ELEVEN_LINE}" in extend
    assert f"3. {PHOTO_LINES[2]} · {ONE_PM_LINE}" in extend


@pytest.mark.parametrize(("proposed", "shown"), [
    pytest.param([5, 0, 1, 2, 3, 4], [0, 0, 1, 2, 3, 4], id="late-opening"),
    pytest.param([0, 1, 0, 2], [0, 1, 1, 2], id="return"),
    pytest.param([1, 0, 1], [0, 0, 1], id="more-photographs-win"),
    pytest.param([0, 1, 2], [0, 1, 2], id="already-in-order"),
])
def test_the_guard_shows_the_plans_examples(proposed, shown):
    assert in_time_order(proposed) == shown


@pytest.mark.parametrize(("proposed", "shown"), [
    pytest.param([1, 0], [1, 1], id="tie-keeps-the-earlier-passage"),
    pytest.param([2, 2, 0, 1], [0, 0, 0, 1], id="two-photographs-beat-one-repeated"),
    pytest.param([3, 1, 2, 0], [1, 1, 2, 2], id="a-late-tail-is-held"),
    pytest.param([4, 3, 2, 1, 0], [4, 4, 4, 4, 4], id="all-backwards"),
    pytest.param([2], [2], id="one-passage"),
])
def test_the_guard_on_edge_lists(proposed, shown):
    assert in_time_order(proposed) == shown


def _best_forward_set(photos: list[int]) -> tuple[int, int]:
    """Brute force: the size of the largest never-decreasing subsequence, and the most
    different photographs any subsequence of that size shows."""
    for size in range(len(photos), 0, -1):
        distinct = [len(set(chosen)) for chosen in itertools.combinations(photos, size)
                    if all(a <= b for a, b in itertools.pairwise(chosen))]
        if distinct:
            return size, max(distinct)
    return 0, 0


RANDOM_SEED_order = 82


RANDOM_LISTS = 400


def test_the_guard_never_goes_back_and_keeps_the_most_matches_on_any_list():
    generator = random.Random(RANDOM_SEED_order)
    for _ in range(RANDOM_LISTS):
        photos = [generator.randrange(6) for _ in range(generator.randrange(1, 9))]

        shown = in_time_order(photos)

        size, distinct = _best_forward_set(photos)
        assert len(shown) == len(photos), photos
        assert all(a <= b for a, b in itertools.pairwise(shown)), (photos, shown)
        assert sum(a == b for a, b in zip(photos, shown)) == size, (photos, shown)
        assert len(set(shown)) == distinct, (photos, shown)
        assert set(shown) <= set(photos), (photos, shown)


TEXTS = ("The boat.", "The gulls.", "The sunset.", "The walk home.")


LISTING = ["one", "two", "three", "four"]


class Voting_order:
    """Answers each matching call with the next 1-based photograph, or raises."""

    def __init__(self, answers):
        self.answers = list(answers)

    def text_complete(self, *_args, **_kwargs):
        answer = self.answers.pop(0) if self.answers else "{}"
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"photo": answer + 1}) if isinstance(answer, int) else answer


def _came_with(photos) -> Story:
    return Story(narration=" ".join(TEXTS), cards=((1, "The turn"),), music_prompt="strings",
                 narrator="xenia", script=tuple(zip(photos, TEXTS)),
                 voices=("", "aidar", "", ""), score=((0, "piano"),))


def test_votes_that_go_back_in_time_are_held_and_recorded():
    story = _came_with([0, 1, 2, 3])

    matched = match_photographs(Voting_order([3, 0, 1, 2]), "m", story, LISTING, 4, None)

    # The guard plays [0, 0, 1, 2]; four passages over four photographs then show each one
    # once, in time order, instead of repeating photograph 0 (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert [text for _, text in matched.script] == list(TEXTS)
    assert matched.votes == (3, 0, 1, 2)
    assert matched.held == (0, 1, 2, 3)
    assert matched.memory_order == "broken"
    assert (matched.cards, matched.voices, matched.score, matched.narrator,
            matched.narration) == (story.cards, story.voices, story.score, story.narrator,
                                   story.narration)


def test_stage_2s_own_photographs_are_guarded_when_no_vote_comes():
    story = _came_with([2, 0, 1, 3])

    matched = match_photographs(Voting_order(["{}", "{}", "{}", "{}"]), "m", story, LISTING, 4,
                                None)

    # The guard plays [0, 0, 1, 3]; the repeat moves on, so each photograph shows once
    # (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert matched.votes == (None, None, None, None)
    assert matched.held == (0, 1, 2)
    assert matched.memory_order == "broken"


def test_a_matcher_that_fails_part_way_still_never_goes_back():
    story = _came_with([0, 1, 2, 0])

    matched = match_photographs(Voting_order([2, RuntimeError("gone")]), "m", story, LISTING, 4,
                                None)

    # The guard plays [1, 1, 2, 2]; four passages over four photographs then show each one
    # once, in time order (TECH-86).
    assert [photo for photo, _ in matched.script] == [0, 1, 2, 3]
    assert matched.votes == (2, None, None, None)
    assert matched.held == (0, 3)
    assert [text for _, text in matched.script] == list(TEXTS)
