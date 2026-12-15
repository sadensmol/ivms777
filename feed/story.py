"""The story pass (design §11.1) — the ONE model call in the whole film pipeline.

The director owns craft, which is measurable. This owns story, which is taste: what
the film says, how it says it, and what it should sound like. It is one call, made
offline, and its output is text — so a failure costs the words, never the film.

The shot lines exist because the raw captions cannot carry a film: `photos.ai_title`
is object labelling ("Spray Bottle in Hand"), accurate and inert. The model is given
those labels plus the memory's own description and asked for something a person would
write under a photograph.
"""

import itertools
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from feed.director import Edit
from feed.language import DEFAULT
from feed.signals import UNKNOWN_DATES

logger = logging.getLogger(__name__)

# The narration carries the film; the on-screen text does not. An earlier version
# asked for a line per shot at <= 6 words and 3-5 sentences of narration — which
# specifies CAPTIONS, not a story, and read exactly that way ("Two people outdoors").
#
# The length SCALES WITH THE PHOTOGRAPHS, because the narration decides the runtime
# (§11.1) and the runtime is shared out among the shots. A fixed 200-400 words over a
# three-photo memory is 60 seconds of speech across three pictures — a 40-second hold
# on a single still, which is not a long take, it is a stall.
WORDS_PER_SHOT = (14, 22)
# ROOM PER NOTE, on top of the photographs' share. A note is not free: it is a fact the
# story has to carry, in its own place, with enough words around it to read as prose
# rather than as an inserted line. Without this the budget counted only photographs — a
# three-photograph memory was told to write 55-75 words TOTAL while two notes worth 32
# words of content were "not optional", so the model obeyed the cap and dropped one.
# That was the whole reason a viewer's sentence kept vanishing from their own film.
WORDS_PER_NOTE = 30
# Floor: below this there is no story, only a caption. Ceiling: past this a "short
# film" is a podcast, however many photographs are available.
NARRATION_BOUNDS = (55, 400)


def narration_words(shot_count: int, note_count: int = 0) -> tuple[int, int]:
    """The word band to ask for, given the photographs to fill AND the notes to carry.

    The CEILING is hard — a short film is not a podcast however many photographs are
    available — so a memory big enough to hit it gets a narrower band rather than one
    that overshoots. The notes' room is added ON TOP of the ceiling on purpose: the
    viewer's own words are the one thing that is never traded away for brevity.
    """
    per_low, per_high = WORDS_PER_SHOT
    floor, ceiling = NARRATION_BOUNDS
    high = max(floor + 20, min(ceiling, shot_count * per_high))
    low = max(floor, min(high - 20, shot_count * per_low))
    room = note_count * WORDS_PER_NOTE
    return low + room, high + room


def _note_count(notes: str) -> int:
    """How many notes the prompt carries. Counts OUR OWN position markers, written by
    `notes.notes_for_prompt` — not the viewer's words."""
    return sum(1 for line in notes.splitlines() if line.strip().startswith("[at "))


# How many shots get a title card. Sparse on purpose: a card every shot competes with
# the photograph, and 40 of them is a caption track, not a film.
MAX_TITLE_CARDS = 6

# What the model is allowed to WRITE. A 200-400 word narration plus cards does not fit
# in 900.
MAX_OUTPUT_TOKENS = 2000

# --- fitting the prompt to the server (§11.1) ---------------------------------------
# llama-server does NOT truncate a prompt it cannot fit: it rejects the whole call
# ("request (6306 tokens) exceeds the available context size (4096 tokens)"), the story
# comes back empty, and the film fails for want of narration. The photo listing is the
# only part that grows without limit — one brief per photograph, ~130 tokens each, so a
# 40-shot memory spent 5 258 of its 6 297 tokens on it — so that is what gets cut to fit
# whatever context the server actually serves.
#
# Tokens are ESTIMATED from characters: `app` is a thin client (§5.1) and has no
# tokenizer. Measured on this very prompt, 22 424 chars = 6 297 tokens (ru) and 22 729 =
# 6 388 (en), i.e. ~3.5 chars/token; 3.0 is used here so the estimate errs towards
# trimming a little too much rather than one token too few.
CHARS_PER_TOKEN = 3.0
# The chat template's own tokens, which the server counts on top of the prompt.
CHAT_TEMPLATE_TOKENS = 256
# Room kept for the answer plus the chat template — the server counts the request as
# prompt + what it is asked to generate.
RESERVED_TOKENS = MAX_OUTPUT_TOKENS + CHAT_TEMPLATE_TOKENS
# The DRESS answer is not a story: one `{"sentence", "shot", "voice"}` entry per passage,
# at most six cards, a cast, a music prompt and a two-to-four-part score plan. Keeping the
# story's 2000 tokens free for it refused ordinary memories on a 4096 context (a 3-photo
# Automatic memory's prompt is ~1900 tokens, and only 1840 were left). These are
# ESTIMATES from the schema, not measurements: ~20 tokens per entry, ~450 for the rest.
# They decide only the cut and the refusal; the call still asks for up to
# MAX_OUTPUT_TOKENS, so an answer longer than the estimate runs on into whatever room the
# context has left rather than being stopped at the estimate.
DRESS_ANSWER_BASE_TOKENS = 450
DRESS_ANSWER_TOKENS_PER_PASSAGE = 20
# How short a text the story prompts' cut may leave (§11.1). Lower than a brief's floor
# below: a 40-photograph memory with 40 passages fits a 4096 context only with its lines
# near this length, and a short line beats no title cards and no cast at all.
MIN_CUT_CHARS = 30
# Below this a brief says nothing about its photograph, and a story written from
# nothing is worse than a shorter listing. A memory whose listing cannot fit even at
# this width is over the context however it is cut — that is a floor, not a promise,
# and it is logged.
MIN_BRIEF_CHARS = 80
# `"40. "` plus the clip marker and the newline — charged per line so the estimate is
# the WHOLE listing rather than just its briefs.
LINE_OVERHEAD_CHARS = 7
# How many times the telling prompt is cut and counted again. A cut is sized from the
# last count, so one round is normally enough; the rest absorb rounding and a server
# count that is not linear in characters.
MAX_FIT_ROUNDS = 6
_MUSIC_TAIL = (
    "Atmospheric cinematic instrumental, slow, warm pads and soft piano, gentle, "
    "unobtrusive, no vocals, no drums."
)

STORY_SCHEMA: dict = {
    "type": "object",
    "properties": {
        # THE SPINE, and the film's FIRST CITIZEN. An ordered list of `{text, shot}`:
        # a passage of the STORY, and the photograph shown while it is spoken.
        #
        # The story leads and the photographs illustrate it — not the other way round.
        # So a passage may reuse a photograph already seen, and a photograph the story
        # has no use for is simply not shown. A list with one entry per photo is a
        # caption track; this is a film.
        #
        # Writing it this way is also what makes the film SYNCHRONISED by construction:
        # each passage is spoken as its own audio segment, so the shot begins exactly
        # when its words do. The alternative — prose, then guessing which sentence goes
        # with which picture — is where sync died (§11.1).
        "script": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot": {"type": "integer"},
                    # WHICH SENTENCE of the story this is — 1-based, in the order they
                    # were given. The words themselves are not the model's to write
                    # here: the story was written in its own pass and is not up for
                    # revision by a matching call (§11.1).
                    "sentence": {"type": "integer"},
                    # REQUIRED, but an EMPTY STRING means "the film's narrator" — the
                    # model must decide for every passage rather than omit the key,
                    # which is what an optional field gets you under a strict decoder.
                    "voice": {"type": "string"},
                },
                "required": ["shot", "sentence", "voice"],
            },
        },
        "narration": {"type": "string"},
        # The film's own narrator, chosen from the speakers offered in the prompt.
        "narrator": {"type": "string"},
        # `[{"sentence": <1-based sentence>, "text": "..."}]` — only the beats worth
        # titling, NOT one per sentence. A sentence, not a photograph: one photograph can
        # carry two passages.
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sentence": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["sentence", "text"],
            },
        },
        "music_prompt": {"type": "string"},
        # What the film's idea asks of the music, in one English sentence (§11.1). Required
        # only when the prompt carries an idea (`_schema`).
        "music_asked": {"type": "string"},
        # WHERE THE MUSIC CHANGES (§11.1). `[{"from": <1-based passage>, "brief": "…"}]`
        # — two to four moments, each naming what the score becomes there. The model
        # that wrote the passages is the one that knows where the film turns; a single
        # `music_prompt` can only describe the average of the whole memory, which is
        # what made every film sound like the same bed under different pictures.
        "score": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"from": {"type": "integer"}, "brief": {"type": "string"}},
                "required": ["from", "brief"],
            },
        },
    },
    # `narrator` IS REQUIRED. It was optional, and a strict-schema decoder emits only
    # what it must: gemma returned no narrator on every single film, so every film fell
    # back to the mood's default speaker and a viewer's "[суровый мужской голос]" was
    # read by a woman with nothing saying why (measured — `decisions.cast` showed
    # `narrator_asked=""` on a ru film whose notes asked for a voice).
    "required": ["script", "cards", "music_prompt", "narrator"],
}

# More changes than this is not a score, it is a playlist — and each one costs a whole
# generation (`feed/score.py`).
MAX_SCORE_SECTIONS = 4

_LANGUAGE_NAME = {"en": "English", "ru": "Russian"}
# A script that must be present for the output to count as written in that language.
# gemma4-E2B silently ignores "write in Russian" and answers in English — a Russian
# voice reading English text is worse than no narration, so the result is CHECKED and
# the call retried once with a blunter instruction.
_REQUIRED_SCRIPT = {"ru": ("\u0400", "\u04FF")}


def _is_in_language(text: str, language: str) -> bool:
    span = _REQUIRED_SCRIPT.get(language)
    if span is None or not text:
        return True
    low, high = span
    return any(low <= ch <= high for ch in text)


@dataclass(frozen=True)
class Story:
    narration: str
    cards: tuple[tuple[int, str], ...]   # (0-based passage index, text)
    music_prompt: str
    # The speaker the whole film is read by, and per passage an optional different one.
    # Validated against the catalog before use (`feed/voice.py`).
    narrator: str = ""
    # `(0-based shot index, what the voice says over it)`, IN RUNNING ORDER. This is
    # the film: the order the photographs appear in, and the words spoken over each.
    # Empty only when the model would not produce one, in which case the film falls
    # back to the old "prose plus a guess" path.
    script: tuple[tuple[int, str], ...] = ()

    # Per-passage speaker overrides, positionally matching `script`. Empty string means
    # "the film's narrator".
    voices: tuple[str, ...] = ()

    # `(0-based passage index, what the music becomes there)`, in order. The story's own
    # plan for the score (§11.1); empty when it did not make one, in which case
    # `feed/score.py` splits the film evenly instead.
    score: tuple[tuple[int, str], ...] = ()

    # Whether the proposed photographs, before the time guard, are introduced in the
    # order they were taken (§11.1), "kept" or "broken". A diagnostic: `held` says what
    # the guard changed.
    memory_order: str = "kept"

    # False when stage 2's photographs came from `_even`, not from the model's match.
    matched: bool = True

    # Per passage, the 0-based photograph its own matching call chose; None when it gave
    # no vote and the passage kept the photograph it came with.
    votes: tuple[int | None, ...] = ()

    # What the film's idea asks of the music, as one English sentence; "" when nothing.
    music_asked: str = ""

    # Per story check round, the problems found; empty when the story was not checked.
    review: tuple[tuple[str, ...], ...] = ()

    # The 0-based passages whose photograph the time guard changed (§11.1, TECH-82).
    held: tuple[int, ...] = ()

    @property
    def chunks(self) -> list[str]:
        """The exact strings to hand to the voice, in order, so that segment `i` of the
        returned audio is the narration for shot `i` of the script."""
        return [text for _, text in self.script]

    def lines_for(self, shot_count: int) -> list[str]:
        """The per-shot text, empty everywhere except at a title card. The director
        takes a full-length list, so the sparseness is expressed here."""
        lines = [""] * shot_count
        for index, text in self.cards:
            if 0 <= index < shot_count:
                lines[index] = text
        return lines


def write_story(
    client, model: str, *, title: str, description: str, edit: Edit,
    shots: list[str] | None = None, language: str = DEFAULT, digest: str = "",
    notes: str = "", directions: str = "", speakers: str = "",
    context_tokens: int | None = None, photos: list[str] | None = None,
    facts: str = "", cancelled: Callable[[], bool] | None = None, teller: str = "",
    idea: str = "",
    tribute: str = "",
    times: Sequence[str] = (),
    span: str = "",
) -> Story:
    """The film's words, in TWO STAGES (design §11.1).

    1. **Tell the story** — prose, in the film's language, with a beginning, a middle
       and an end, carrying every note. Nothing else: no photographs to number, no
       cards, no cast. One job, which is the only way this model writes a story rather
       than a caption per picture. It is WRITTEN FROM `photos` — what each photograph
       shows, in the order they were taken — plus `facts` (the digest without its guessed
       labels). `digest`, labels and all, goes to stage 2 only. `times` holds when each
       photograph was taken (`YYYY-MM-DD HH:MM`, "" when unknown), in the same order; it
       ends that photograph's line.
    2. **Cut it to the pictures and dress the film** — a second call gives each SENTENCE
       its photograph and adds the title cards, the narrator, any per-passage voice and
       the score plan. It never rewrites a word: the story is already written. Each
       sentence's photograph is then asked for again, on its own (`match_photographs`).

    The story is told in the first person. `teller` names who tells it — the person of
    the saved voice the user chose as narrator; "" keeps the "I" unnamed. `tribute` names
    the person a tribute is about (§11.1): the story is told as a funny tribute to them;
    "" for any other memory.

    `idea` is the film's idea from the person (`memory_ideas`): it leads both calls and
    decides the plot, the angle and the tone. "" leaves both prompts as they were.

    `span` is the time the photographs cover (`signals.span`): "" for one calendar day,
    else the prompts tell the real span and a one-day claim is a problem (§11.1).

    Between the two, the story is checked and repaired against what was asked for — the
    film's language, its length, and every one of the viewer's notes. Before any of that
    it is CHECKED for sense (`story_problems` and one review call) and written again with
    its problems, at most `MAX_REWRITES` times; `Story.review` records each round.

    NEVER raises: a film with no words still plays.
    """
    low, high = narration_words(len(edit.shots), _note_count(notes))
    dated = list(itertools.zip_longest(photos or [], times[: len(photos or [])],
                                       fillvalue=""))
    known = "\n".join([f"{i}. {text} · {when}" if when else f"{i}. {text}"
                       for i, (text, when) in enumerate(dated, 1)]
                      + ([facts] if facts else []))
    def retell(revise: str) -> str:
        return _tell(client, model, title, description, dated, facts, notes, language,
                     low, high, teller, idea, tribute, context_tokens=context_tokens,
                     span=span, revise=revise)

    prose = retell("")
    if prose and not _is_in_language(prose, language):
        # Composing in a second language is hard for a small model; TRANSLATING text it
        # can already see is much easier, so the fallback is a translation pass rather
        # than another attempt at the same hard task.
        logger.warning("the story came back in the wrong language; translating to %s",
                       language)
        prose = _translate_text(client, model, prose, language)
    if not prose:
        logger.error("no story could be written in %s; the film plays without a voice",
                     language)
        return Story(narration="", cards=(), music_prompt=_fallback_music(title))
    prose, review = _checked(client, model, prose, title,
                             [f"{text} · {when}" if when else text for text, when in dated],
                             facts, language, span, context_tokens, retell)
    # A [bracket] is an INSTRUCTION and is never narrated (§11.3). The story pass is
    # told that and still copies one into its first sentence, which the voice then reads
    # aloud — "суровый мужской голос" spoken over the opening shot. Stripped here, where
    # it cannot be forgotten.
    count = len(edit.shots)
    told = [text for text in
            (_BRACKET.sub(" ", part).strip()
             for part in sentences(prose, at_least=count)) if text]
    told = _long_enough(client, model, told, title, known, language, low, teller, span)
    told = _enough_passages(client, model, told, title, known, language, count, teller, span)
    told = _with_uncovered(client, model, told, notes, language)
    told = _in_place(told, notes)
    story = _dress(client, model, told, title, description, edit, shots, language,
                   digest, notes, directions, speakers, context_tokens, photos, cancelled,
                   idea=idea)
    return replace(story, review=review)


MAX_REWRITES = 2
# A sentence that says the same three words twice says nothing: "рядом с кем-то, а рядом с
# кем-то" is what a 2B model writes when it has run out of people (TECH-86).
REPEATED_RUN_WORDS = 3
_WORD = re.compile(r"\w+(?:-\w+)*")
# Words that make the film ONE DAY. Only a problem when the photographs are not (§11.1).
_ONE_DAY = {
    "ru": re.compile(r"(?<!\w)(?:один день|одного дня|этот день|этого дня|этом дне|тот день|"
                     r"того дня|том дне|весь день|сегодня)(?!\w)", re.IGNORECASE),
    "en": re.compile(r"\b(?:one day|this day|that day|the same day|all day|today)\b",
                     re.IGNORECASE),
}
_REPEAT_PROBLEM = {
    "ru": "В одном предложении дважды сказано «{run}»: {sentence}",
    "en": 'One sentence says "{run}" twice: {sentence}',
}
_ONE_DAY_PROBLEM = {
    "ru": "Фотографии сняты в разные дни ({span}), а здесь это один день: {sentence}",
    "en": "The photographs were taken on different days ({span}), but this makes it one "
          "day: {sentence}",
}


def story_problems(text: str, language: str, *, span: str = "") -> list[str]:
    """The deterministic story check: a sentence repeating a run of three or more words,
    and, when `span` is not "", a claim that the film is one day. One line per problem,
    quoting its sentence, so a rewrite knows what to fix."""
    problems: list[str] = []
    one_day = _ONE_DAY.get(language, _ONE_DAY[DEFAULT])
    for sentence in (part.strip() for part in _SENTENCE.findall(text)):
        if not sentence:
            continue
        words = _WORD.findall(sentence.casefold())
        runs = [tuple(words[at:at + REPEATED_RUN_WORDS])
                for at in range(len(words) - REPEATED_RUN_WORDS + 1)]
        repeated = next((run for at, run in enumerate(runs) if run in runs[:at]), None)
        if repeated is not None:
            problems.append(_REPEAT_PROBLEM.get(language, _REPEAT_PROBLEM[DEFAULT]).format(
                run=" ".join(repeated), sentence=sentence))
        if span and one_day.search(sentence):
            problems.append(_ONE_DAY_PROBLEM.get(language, _ONE_DAY_PROBLEM[DEFAULT]).format(
                span=span, sentence=sentence))
    return problems


_REVIEW_SCHEMA: dict = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"},
                   "problems": {"type": "array", "items": {"type": "string"}}},
    "required": ["ok", "problems"],
}
REVIEW_OUTPUT_TOKENS = 400
_REVIEW_PROMPT = {
    "ru": ("ПРОВЕРЬ РАССКАЗ. Его прочитают вслух в фильме из фотографий ({title}).{when}\n\n"
           "ФАКТЫ, из которых он написан:\n{listing}\n\n"
           "РАССКАЗ:\n{story}\n\n"
           "Найди всё, что заметит слушатель: фразу без смысла или ни о чём («рядом с "
           "кем-то, а рядом с кем-то»), повтор без причины, то, что противоречит фактам"
           "{time}. Вкус и стиль не трогай. "
           'Верни JSON: {{"ok": true, если ошибок нет, "problems": [по строке на ошибку, '
           "с цитатой]}}"),
    "en": ("REVIEW THE STORY. It will be read aloud over a film of photographs "
           "({title}).{when}\n\n"
           "THE FACTS it was written from:\n{listing}\n\n"
           "THE STORY:\n{story}\n\n"
           "Find everything a listener would notice: a phrase that makes no sense or says "
           "nothing ('next to someone, and next to someone'), a repeat for no reason, a "
           "claim the facts contradict{time}. Leave taste and style alone. "
           'Return JSON: {{"ok": true when there is no problem, "problems": [one line per '
           "problem, quoting it]}}"),
}
_REVIEW_TIME = {
    "ru": ", а также слова о том, что всё было в один день или за один вечер, хотя "
          "фотографии сняты в разные дни",
    "en": ", and any claim that it all happened on one day or one evening, when the "
          "photographs were taken on different days",
}
_REVISE = {
    "ru": ("\n\nТВОЙ ЧЕРНОВИК:\n{draft}\n\nЧТО ИСПРАВИТЬ — напиши весь рассказ заново, "
           "сохрани удачное и исправь каждое из этого:\n{problems}\n"
           'Верни JSON: {{"story": "..."}}'),
    "en": ("\n\nYOUR DRAFT:\n{draft}\n\nPROBLEMS TO FIX — write the whole story again, "
           "keep what works and fix every one of these:\n{problems}\n"
           'Return JSON: {{"story": "..."}}'),
}


def _review(client, model: str, prose: str, title: str, photos: Sequence[str], facts: str,
            language: str, span: str, context_tokens: int | None) -> list[str]:
    """One model call that reads the story against its facts. Its problems, or [] when
    the call fails or its answer is unusable: a broken check never breaks a film."""
    template = _REVIEW_PROMPT.get(language, _REVIEW_PROMPT[DEFAULT])
    when = f" {_when(span, language)}" if span else ""
    time = _REVIEW_TIME.get(language, _REVIEW_TIME[DEFAULT]) if span else ""
    fixed = len(template.format(title=title, when=when, listing=facts, story=prose, time=time))
    listing = _listing(list(photos), len(photos),
                       brief_chars(len(photos), fixed, context_tokens))
    prompt = template.format(title=title, when=when, time=time, story=prose,
                             listing="\n".join(part for part in (listing, facts) if part) or "-")
    try:
        payload = _loads(client.text_complete(
            model, [{"role": "user", "content": prompt}],
            json_schema=_REVIEW_SCHEMA, temperature=0, max_tokens=REVIEW_OUTPUT_TOKENS,
        ))
    except Exception:
        logger.warning("the story review failed; the story is kept unchecked", exc_info=True)
        return []
    ok, problems = payload.get("ok"), payload.get("problems")
    if type(ok) is not bool or not isinstance(problems, list):
        logger.warning("the story review answered no verdict; the story is kept unchecked")
        return []
    if ok:
        return []
    return [str(problem).strip() for problem in problems if str(problem).strip()]


def _checked(client, model: str, prose: str, title: str, photos: Sequence[str], facts: str,
             language: str, span: str, context_tokens: int | None,
             retell: Callable[[str], str]) -> tuple[str, tuple[tuple[str, ...], ...]]:
    """The story, CHECKED and rewritten until it passes, at most `MAX_REWRITES` times
    (§11.1). Each round's problems are returned with it. A rewrite that fails, comes back
    empty or in another language is dropped, and the story before it stands."""
    rounds: list[tuple[str, ...]] = []
    for rewrites in range(MAX_REWRITES + 1):
        problems = (story_problems(prose, language, span=span)
                    + _review(client, model, prose, title, photos, facts, language, span,
                              context_tokens))
        rounds.append(tuple(problems))
        if not problems or rewrites == MAX_REWRITES:
            break
        logger.info("the story has %d problems; writing it again: %s", len(problems), problems)
        revise = _REVISE.get(language, _REVISE[DEFAULT]).format(
            draft=prose, problems="\n".join(f"- {problem}" for problem in problems))
        rewritten = retell(revise)
        if not rewritten or not _is_in_language(rewritten, language):
            logger.warning("the story could not be written again; the draft stands")
            break
        prose = rewritten
    return prose, tuple(rounds)


def introduces_in_order(photos: Sequence[int]) -> bool:
    """Whether each photograph first appears only after every lower-numbered one has.
    A return to an earlier photograph is always allowed."""
    first = list(dict.fromkeys(photos))
    return first == sorted(first)


def in_time_order(photos: Sequence[int]) -> list[int]:
    """Each passage's photograph, changed so the film never goes back in time (§11.1).

    The photographs are numbered in the order they were taken. It keeps as they are the
    most passages whose photographs never go back; on a tie, the set that shows the most
    different photographs; on a further tie, the earliest passages. Any other passage
    holds the photograph before it; one before the first kept passage takes that one's
    photograph.
    """
    count = len(photos)
    if not count:
        return []
    # From passage i on: (passages kept, different photographs) of the best forward run.
    best = [(1, 1)] * count
    for i in reversed(range(count)):
        for j in range(i + 1, count):
            if photos[j] >= photos[i]:
                kept, shown = best[j]
                best[i] = max(best[i], (kept + 1, shown + (photos[j] != photos[i])))
    at = best.index(max(best))
    kept_at = [at]
    while best[at][0] > 1:
        at = next(j for j in range(at + 1, count)
                  if photos[j] >= photos[at]
                  and (best[j][0] + 1, best[j][1] + (photos[j] != photos[at])) == best[at])
        kept_at.append(at)
    kept = set(kept_at)
    final: list[int] = []
    for i, photo in enumerate(photos):
        if i in kept:
            final.append(photo)
        else:
            final.append(final[-1] if final else photos[kept_at[0]])
    return final


def moved_on(photos: Sequence[int], shot_count: int) -> list[int]:
    """The guarded photographs (`in_time_order`), with every repeat that time order allows
    replaced by a photograph not shown yet (§11.1, TECH-86, the owner's rule "Both").

    The film still never goes back in time, and it shows as many different photographs as
    it can: every passage a different one when there are no more passages than
    photographs, else every photograph, with a repeat only where the passages outnumber
    them. Among those films it keeps the one closest to the guarded matches (the smallest
    sum of how far each passage's photograph moved; on a tie, the one that moves on
    sooner, so a repeat that cannot be avoided comes late), so
    a run of passages matched to one photograph takes the unshown photographs around it,
    earlier ones too: over 4 photographs, `[3,3,3,3]` and `[2,2,2,2]` play `[0,1,2,3]`.
    """
    count = len(photos)
    if not count or shot_count <= 0:
        return list(photos)
    # Every passage a different photograph, else every photograph shown (steps of 0 or 1).
    distinct = count <= shot_count
    infinite = float("inf")
    # cost[at][photo]: the least total move of passages 0..at with passage `at` on `photo`.
    cost = [[infinite] * shot_count for _ in range(count)]
    came_from = [[-1] * shot_count for _ in range(count)]
    for at in range(count):
        lowest = at if distinct else 0
        highest = shot_count - count + at if distinct else min(at, shot_count - 1)
        for photo in range(max(lowest, 0), highest + 1):
            if not distinct and shot_count - 1 - photo > count - 1 - at:
                continue  # too few passages left to reach the last photograph
            here = abs(photo - photos[at])
            if at == 0:
                if distinct or photo == 0:
                    cost[at][photo] = here
                continue
            before = range(photo) if distinct else (photo - 1, photo)
            best = min(((cost[at - 1][previous], -previous) for previous in before
                        if previous >= 0 and cost[at - 1][previous] < infinite),
                       default=None)
            if best is not None:
                cost[at][photo] = best[0] + here
                came_from[at][photo] = -best[1]
    last = count - 1
    ends = [shot_count - 1] if not distinct else range(shot_count)
    photo = -min((cost[last][end], -end) for end in ends if cost[last][end] < infinite)[1]
    final = [photo]
    for at in range(last, 0, -1):
        photo = came_from[at][photo]
        final.append(photo)
    return final[::-1]


def _dress(client, model: str, told: list[str], title: str, description: str, edit: Edit,
           shots: list[str] | None, language: str, digest: str, notes: str,
           directions: str, speakers: str, context_tokens: int | None,
           photos: list[str] | None = None,
           cancelled: Callable[[], bool] | None = None, *, idea: str = "") -> Story:
    """Stage 2: which photograph carries each sentence, plus the cards, the cast and the
    score plan. Asked ONCE, then repaired — and repaired hard, because the story itself
    is already safe: the worst a bad answer here can do is show the wrong picture.

    Each sentence is then matched to its photograph on its own, and the film is kept from
    going back in time (§11.1)."""
    story = _attempt(client, model, title, description, edit, shots, language,
                     digest, notes, directions, speakers, insist=False,
                     context_tokens=context_tokens, told=told, idea=idea)
    # A bracket asking for a voice that was never cast is silent: the film looks fine
    # and something the person asked for is simply gone. This does not read the bracket
    # — it notices one exists and was not answered (§11.3).
    if (_asks_for_a_voice(notes) and speakers
            and not any(v.strip() for v in story.voices)):
        logger.warning("the notes ask for a voice and none was cast; asking again")
        second = _attempt(
            client, model, title, description, edit, shots, language, digest,
            notes + "\n\nTHE NOTES CONTAIN [BRACKETS] AND YOU CAST NO VOICE FOR ANY "
            "PASSAGE. A bracket describing how something should SOUND is an "
            "instruction: work out which sentence it belongs to and give that sentence "
            'a "voice" from the list, in the wording they used, whatever language it '
            "is in. Leave every other sentence without one so the film keeps its "
            "narrator.",
            directions, speakers, insist=False, context_tokens=context_tokens, told=told,
            idea=idea,
        )
        if second.script and any(v.strip() for v in second.voices):
            story = second
    story = match_photographs(client, model, story,
                              photos or shots or [shot.line for shot in edit.shots],
                              len(edit.shots), context_tokens, cancelled)
    final = [index for index, _text in story.script]
    left_out = sorted(set(range(len(edit.shots))) - set(final))
    if left_out:
        logger.info("no sentence is about photographs %s; they are left out", left_out)
    if story.held:
        logger.info("passages %s hold the photograph before them so the film never goes "
                    "back in time; it shows %s", list(story.held), final)
    return story


_MATCH_SCHEMA: dict = {
    "type": "object", "properties": {"photo": {"type": "integer"}}, "required": ["photo"],
}
MATCH_OUTPUT_TOKENS = 32
# NO ORDER CLAUSE: a call sees one sentence, so it has no position to judge an order from,
# and an untested clause can bias a 2B model towards low numbers (§11.1).
_MATCH_PROMPT = ("These are the numbered photographs of a film:\n{listing}\n\n"
                 "This sentence is spoken over one of them.\n"
                 "Sentence: {sentence}\n\n"
                 "Which numbered photograph does this sentence describe? "
                 'Return JSON: {{"photo": <the photograph\'s number>}}')


def match_photographs(client, model: str, story: Story, texts: list[str], shot_count: int,
                      context_tokens: int | None,
                      cancelled: Callable[[], bool] | None = None) -> Story:
    """Each passage's photograph, asked for on its own (§11.1): one call, one sentence.

    Stage 2 picks every photograph in one sampled answer beside everything else it is
    asked for, which is how two cats ended up on the picture of one. A usable answer
    proposes its passage's photograph; anything else proposes the photograph the passage
    came with: stage 2's, or an edited narration's stored one. `in_time_order` then keeps
    the film from going back in time, `moved_on` gives every repeat the time order allows
    to an unshown photograph, and `held` names the passages whose photograph they changed. Only photographs change, so the voices, cards and
    score stay on their passages. `memory_order` is read from the proposed photographs.
    NEVER raises.
    """
    votes: list[int | None] = [None] * len(story.script)
    for at, (_index, text) in enumerate(story.script):
        # Up to MAX_PASSAGES calls of up to two minutes each: Cancel must not wait for them.
        if cancelled is not None and cancelled():
            break
        fixed = len(_MATCH_PROMPT.format(listing="", sentence=text))
        listing = _listing(texts, shot_count, brief_chars(shot_count, fixed, context_tokens))
        try:
            raw = client.text_complete(
                model,
                [{"role": "user",
                  "content": _MATCH_PROMPT.format(listing=listing, sentence=text)}],
                json_schema=_MATCH_SCHEMA, temperature=0, max_tokens=MATCH_OUTPUT_TOKENS,
            )
        except Exception:
            logger.exception("matching passage %d failed; the photographs it came with "
                             "stand from there on", at)
            break
        try:
            photo = _loads(raw).get("photo")
        except ValueError:
            continue
        if type(photo) is int and 1 <= photo <= shot_count:
            votes[at] = photo - 1
    proposed = [index if vote is None else vote
                for vote, (index, _text) in zip(votes, story.script)]
    final = moved_on(in_time_order(proposed), shot_count)
    return replace(story,
                   script=tuple((photo, text) for photo, (_index, text)
                                in zip(final, story.script)),
                   votes=tuple(votes),
                   held=tuple(at for at, (was, now) in enumerate(zip(proposed, final))
                              if was != now),
                   memory_order="kept" if introduces_in_order(proposed) else "broken")


# --- STAGE 1: THE STORY, and nothing else (§11.1) ------------------------------------
#
# The old single call asked for one JSON object per photograph, each carrying its own
# text. That makes the PHOTOGRAPH the unit of composition, and a 2B model answers
# exactly as asked: one sentence per picture. "На улице был ветер. Обе смотрели в
# объектив." is not a story, it is a caption track — and no amount of "write ONE
# continuous piece" inside the same prompt fixed it, because the output SHAPE was
# asking for captions.
#
# Measured, same model, same memory, minutes apart: freed of the shot bookkeeping it
# wrote "Помнишь тот вечер? … Нарастало странное напряжение. … И вот так всё
# закончилось." — an opening, a rise and an ending. So the story is written FIRST, as
# prose, with no photographs to number; the pictures are matched to it afterwards.
_TELL_PROMPT = {
    "ru": ("Ты пишешь короткий рассказ, который прозвучит закадровым голосом в фильме "
           "из фотографий одного дня. Ты — один из тех, кто прожил этот день, и "
           "рассказываешь его от первого лица («я», «мы»): что происходило, что ты "
           "чувствовал и почему этот момент был важен.\n\n"
           "{teller}"
           "{idea}"
           "ЧТО ЭТО ЗА ДЕНЬ: {title}. {description}\n\n"
           "ЧТО НА ФОТОГРАФИЯХ, в том порядке, в каком они сняты: от первой к "
           "последней. В конце строки может стоять дата и время снимка. Это ФАКТЫ — "
           "рассказ строится на них; не добавляй того, чего здесь нет (погоды, людей, "
           "событий). После описания могут стоять имена людей на снимке — это те, кто "
           "был рядом с тобой:\n"
           "{known}\n\n"
           "РАССКАЗЫВАЙ В ЭТОМ ПОРЯДКЕ: что было раньше, звучит раньше. Не начинай с "
           "поздней фотографии и не возвращайся к ранней, как будто она была потом.\n\n"
           "{notes}"
           "Напиши {low}-{high} слов по-русски, от первого лица. ЭТО РАССКАЗ, А НЕ "
           "ПОДПИСИ К ФОТО: у него есть начало, середина и КОНЕЦ — последнее "
           "предложение закрывает историю. Не описывай кадры («девушка смотрит в "
           "камеру», «обе смотрели в объектив») и не говори «я вижу»: ты был там, а не "
           "смотрел со стороны. Рассказывай, ЧТО ПРОИСХОДИЛО, что ты чувствовал, что "
           "это значило и чем всё закончилось. НЕ ПЕРЕЧИСЛЯЙ МЕТКИ: «свет был "
           "тусклым», «ветер дул снаружи», «атмосфера была хаотичной» — это не "
           "рассказ, а опись. Пусть погода и свет чувствуются в том, что происходит с "
           "людьми. Чувства, мысли и смысл — твои; события, люди, места и погода — "
           "только из фактов выше. Пусть это будет живо и ярко: короткие предложения, "
           "живой язык, это читают вслух. "
           'Верни JSON: {{"story": "..."}}'),
    "en": ("You are writing a short story to be read aloud over a film made of one "
           "day's photographs. You are one of the people who lived this day, and you "
           "tell it in the first person ('I', 'we'): what happened, what you felt, and "
           "why the moment mattered.\n\n"
           "{teller}"
           "{idea}"
           "WHAT THE DAY WAS: {title}. {description}\n\n"
           "WHAT THE PHOTOGRAPHS SHOW, in the order they were taken, first to last. A "
           "line may end with the date and time it was taken. These are the FACTS the "
           "story is built on; add nothing that is not here (no weather, people or "
           "events). A line may name the people in that photograph — they are the ones "
           "who were there with you:\n{known}\n\n"
           "TELL IT IN THIS ORDER: what happened earlier comes earlier. Never open with a "
           "later photograph, and never go back to an earlier one as if it came after.\n\n"
           "{notes}"
           "Write {low}-{high} words in English, in the first person. THIS IS A STORY, "
           "NOT PHOTO CAPTIONS: it has a beginning, a middle and an END — the last "
           "sentence closes it. Never describe the frames ('a woman looks at the "
           "camera', 'both looked into the lens') and never say 'I see': you were "
           "there, not watching. Tell WHAT HAPPENED, what it felt like, what it meant, "
           "and how it ended. NEVER RECITE THE LABELS — 'the light was dim', 'the wind "
           "was outside', 'the mood was chaotic' is an inventory, not a story. Let the "
           "weather and the light be felt in what happens to the people. Your "
           "feelings, thoughts and what it meant are yours to tell; events, people, "
           "places and weather come only from the facts above. Make it vivid and "
           "alive. Short sentences, plain words, it is read aloud. Return JSON: "
           '{{"story": "..."}}'),
}
# A FILM OVER MORE THAN ONE DAY (§11.1): the same story, never told as one day. A tribute's
# photographs are picked from the oldest to the newest, and "one day's photographs" turned
# years of them into "в конце этого дня" (TECH-86). `{when}` gives the real span.
_TELL_SPAN_PROMPT = {
    "ru": ("Ты пишешь короткий рассказ, который прозвучит закадровым голосом в фильме "
           "из фотографий одного воспоминания. {when} Ты — один из тех, кто прожил эти "
           "моменты, и рассказываешь их от первого лица («я», «мы»): что происходило, что "
           "ты чувствовал и почему это было важно.\n\n"
           "{teller}"
           "{idea}"
           "ЧТО ЭТО ЗА ВОСПОМИНАНИЕ: {title}. {description}\n\n"
           "ЧТО НА ФОТОГРАФИЯХ, в том порядке, в каком они сняты: от первой к "
           "последней, с датой съёмки, если она известна. Это ФАКТЫ — рассказ строится на "
           "них; не добавляй того, чего здесь нет (погоды, людей, событий). После описания "
           "могут стоять имена людей на снимке — это те, кто был рядом с тобой:\n"
           "{known}\n\n"
           "РАССКАЗЫВАЙ В ЭТОМ ПОРЯДКЕ: что было раньше, звучит раньше. Не начинай с "
           "поздней фотографии и не возвращайся к ранней, как будто она была потом.\n\n"
           "{notes}"
           "НЕ ВЫДАВАЙ ЭТО ЗА ОДИН ДЕНЬ. Никогда не говори и не намекай, что всё было в "
           "один день или за один вечер — никаких «в тот день», «в этот день», «сегодня». "
           "Моменты, между которыми месяцы и годы, — это разное время: рассказывай их как "
           "время, которое идёт.\n\n"
           "Напиши {low}-{high} слов по-русски, от первого лица. ЭТО РАССКАЗ, А НЕ "
           "ПОДПИСИ К ФОТО: у него есть начало, середина и КОНЕЦ — последнее "
           "предложение закрывает историю. Не описывай кадры («девушка смотрит в "
           "камеру», «обе смотрели в объектив») и не говори «я вижу»: ты был там, а не "
           "смотрел со стороны. Рассказывай, ЧТО ПРОИСХОДИЛО, что ты чувствовал, что "
           "это значило и чем всё закончилось. НЕ ПЕРЕЧИСЛЯЙ МЕТКИ: «свет был "
           "тусклым», «ветер дул снаружи», «атмосфера была хаотичной» — это не "
           "рассказ, а опись. Пусть погода и свет чувствуются в том, что происходит с "
           "людьми. Чувства, мысли и смысл — твои; события, люди, места и погода — "
           "только из фактов выше. Пусть это будет живо и ярко: короткие предложения, "
           "живой язык, это читают вслух. "
           'Верни JSON: {{"story": "..."}}'),
    "en": ("You are writing a short story to be read aloud over a film made of the "
           "photographs of one memory. {when} You are one of the people who lived these "
           "moments, and you tell them in the first person ('I', 'we'): what happened, what "
           "you felt, and why it mattered.\n\n"
           "{teller}"
           "{idea}"
           "WHAT THIS MEMORY IS: {title}. {description}\n\n"
           "WHAT THE PHOTOGRAPHS SHOW, in the order they were taken, first to last, each "
           "with the date it was taken when that is known. These are the FACTS the story "
           "is built on; add nothing that is not here (no weather, people or events). A "
           "line may name the people in that photograph — they are the ones who were "
           "there with you:\n{known}\n\n"
           "TELL IT IN THIS ORDER: what happened earlier comes earlier. Never open with a "
           "later photograph, and never go back to an earlier one as if it came after.\n\n"
           "{notes}"
           "NEVER MAKE IT ONE DAY. Never say or suggest that it all happened on one day or "
           "one evening — no 'that day', 'this day', 'today'. Moments months or years apart "
           "are different times: tell them as time passing.\n\n"
           "Write {low}-{high} words in English, in the first person. THIS IS A STORY, "
           "NOT PHOTO CAPTIONS: it has a beginning, a middle and an END — the last "
           "sentence closes it. Never describe the frames ('a woman looks at the "
           "camera', 'both looked into the lens') and never say 'I see': you were "
           "there, not watching. Tell WHAT HAPPENED, what it felt like, what it meant, "
           "and how it ended. NEVER RECITE THE LABELS — 'the light was dim', 'the wind "
           "was outside', 'the mood was chaotic' is an inventory, not a story. Let the "
           "weather and the light be felt in what happens to the people. Your "
           "feelings, thoughts and what it meant are yours to tell; events, people, "
           "places and weather come only from the facts above. Make it vivid and "
           "alive. Short sentences, plain words, it is read aloud. Return JSON: "
           '{{"story": "..."}}'),
}
_WHEN = {
    "ru": ("Фотографии сняты в разные дни, {span}.", "Когда сняты фотографии, неизвестно."),
    "en": ("The photographs were taken on different days, {span}.",
           "When the photographs were taken is not known."),
}


def _when(span: str, language: str) -> str:
    """The span, said in the film's language: "" for a film of one day."""
    if not span:
        return ""
    dated, unknown = _WHEN.get(language, _WHEN[DEFAULT])
    return unknown if span == UNKNOWN_DATES else dated.format(span=span)


# THE TELLER, when the user chose a saved voice: its person tells the story (§11.1).
# Without it the "I" stays unnamed, so this line is absent rather than empty.
_TELLER = {
    "ru": ("РАССКАЗЧИК: ты — {name}. Рассказывай как {name}, от первого лица. Никогда "
           "не говори о {name} в третьем лице — ни по имени, ни «он» или «она».\n\n"),
    "en": ("THE TELLER: you are {name}. Tell it as {name}, in the first person. Never "
           "speak of {name} in the third person — not by name, not as 'he' or "
           "'she'.\n\n"),
}
# THE FILM'S IDEA, when the person gave one (§11.1): it leads the story. Without it this
# block is absent rather than empty.
_TELL_IDEA = {
    "ru": ("ЗАМЫСЕЛ ФИЛЬМА — его дал сам человек: {idea}\n"
           "Замысел решает сюжет, угол зрения и тон рассказа. Он важнее названия, "
           "описания и всех меток ниже. Факт из замысла — правда. Просьбу о музыке или "
           "о голосе не читай вслух.\n\n"),
    "en": ("THE FILM'S IDEA, from the person whose memory this is: {idea}\n"
           "This idea decides the plot, the angle and the tone of the story. It outranks "
           "the title, the description and every label below. A fact it states is true. "
           "Never read aloud a wish about the music or the voice.\n\n"),
}
# A TRIBUTE (§11): a funny story about one person, mostly for a birthday. The tone is
# the whole point, so it is said before the facts.
_TRIBUTE = {
    "ru": ("ЭТО ПОСВЯЩЕНИЕ. Герой фильма — {name}. Расскажи смешную, весёлую историю, "
           "как тост на дне рождения: добрые шутки, лёгкое поддразнивание, улыбка в "
           "конце. Всё — про {name}.\n\n"),
    "en": ("THIS IS A TRIBUTE to {name}. Make it FUNNY and bright, like a birthday toast: "
           "warm jokes, gentle teasing, a smile at the end. Every part of it is about "
           "{name}.\n\n"),
}
_TELL_NOTES = {
    "ru": ("ЧТО РАССКАЗАЛ САМ ЧЕЛОВЕК. Это правда о том дне, важнее всех меток выше, "
           "и КАЖДОЕ должно прозвучать в рассказе — на своём месте, в том порядке, в "
           "каком записано. Текст в [квадратных скобках] — это указание, как это "
           "произнести; никогда не читай его вслух, просто учти.\n{notes}\n\n"),
    "en": ("WHAT THE PERSON THEMSELVES SAID. This is the truth about the day, it "
           "outranks every label above, and EVERY ONE of them must be in the story, in "
           "its own place, in the order written. Anything in [square brackets] is an "
           "instruction about how it should sound — never read it aloud, just obey "
           "it.\n{notes}\n\n"),
}


_TELL_SPAN_NOTES = {
    "ru": ("ЧТО РАССКАЗАЛ САМ ЧЕЛОВЕК. Это правда об этом воспоминании, важнее всех меток "
           "выше, и КАЖДОЕ должно прозвучать в рассказе — на своём месте, в том порядке, в "
           "каком записано. Текст в [квадратных скобках] — это указание, как это "
           "произнести; никогда не читай его вслух, просто учти.\n{notes}\n\n"),
    "en": ("WHAT THE PERSON THEMSELVES SAID. This is the truth about the memory, it "
           "outranks every label above, and EVERY ONE of them must be in the story, in "
           "its own place, in the order written. Anything in [square brackets] is an "
           "instruction about how it should sound — never read it aloud, just obey "
           "it.\n{notes}\n\n"),
}


def _tell(client, model: str, title: str, description: str,
          photos: Sequence[tuple[str, str]],
          facts: str, notes: str, language: str, low: int, high: int, teller: str,
          idea: str = "", tribute: str = "", *, context_tokens: int | None = None,
          span: str = "", revise: str = "") -> str:
    """The story. One call, one job, no bookkeeping. "" when it could not be written.

    `photos` holds `(what the photograph shows, when it was taken)`, oldest first.
    `span` (not "") tells it over the photographs' real time span, never as one day.
    `revise` is a draft with its problems, appended to ask for the story again (§11.1).

    The prompt is CUT TO FIT `context_tokens` with the answer's room kept (§11.1): the
    description, the idea, each photo line and the facts can be clipped; the title, the
    notes, each photograph's time and a draft to revise cannot."""
    prompts, notes_blocks = ((_TELL_SPAN_PROMPT, _TELL_SPAN_NOTES) if span
                             else (_TELL_PROMPT, _TELL_NOTES))
    template = prompts.get(language, prompts[DEFAULT])
    note_block = (notes_blocks.get(language, notes_blocks[DEFAULT]).format(notes=notes)
                  if notes.strip() else "")
    teller_block = (_TELLER.get(language, _TELLER[DEFAULT]).format(name=teller)
                    if teller else "")
    if tribute:
        teller_block = (_TRIBUTE.get(language, _TRIBUTE[DEFAULT]).format(name=tribute)
                        + teller_block)

    def prompt_with(texts: Sequence[str]) -> str:
        description, idea, facts, *shown = texts
        known = "\n".join([f"{i}. {text} · {when}" if when else f"{i}. {text}"
                           for i, (text, (_whole, when)) in enumerate(zip(shown, photos), 1)]
                          + ([facts] if facts else []))
        idea_block = (_TELL_IDEA.get(language, _TELL_IDEA[DEFAULT]).format(idea=idea)
                      if idea else "")
        return template.format(title=title, description=description, teller=teller_block,
                               idea=idea_block, known=known or "-", notes=note_block,
                               low=low, high=high, when=_when(span, language)) + revise

    fit = _fitted(client, prompt_with, [description, idea, facts, *(text for text, _ in photos)],
                  context_tokens - RESERVED_TOKENS if context_tokens else None)
    if not fit.fits:
        # Refused on an estimate too: the answer here IS the story, and sending it with
        # less than its room is how the answer gets cut mid-JSON.
        logger.error(
            "the telling prompt is %d tokens against a %d-token context with %d kept for "
            "the answer, and nothing more can be cut: it is not sent",
            fit.tokens, context_tokens, RESERVED_TOKENS,
        )
        return ""
    try:
        raw = client.text_complete(
            model, [{"role": "user", "content": fit.prompt}],
            json_schema=_STORY_SCHEMA_TEXT, temperature=0.85,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    except Exception:
        logger.exception("the story pass failed; falling back to a wordless film")
        return ""
    try:
        payload = _loads(raw)
    except ValueError:
        # The call is grammar-constrained, so JSON that does not close was stopped
        # mid-answer — by the token limit. A parse traceback here hid that cause.
        logger.error("the story answer is incomplete JSON (%d characters): the server most "
                     "likely cut it at its token limit; the film has no story", len(raw))
        return ""
    return str(payload.get("story") or "").strip()


@dataclass(frozen=True, slots=True)
class _Fit:
    """The most-cut prompt `_fitted` reached and its last count. `counted`: the text
    server counted it; False when it was estimated from characters."""

    prompt: str
    tokens: int
    counted: bool
    fits: bool


def _fitted(client, prompt_with: Callable[[Sequence[str]], str], texts: list[str],
            room: int | None) -> _Fit:
    """`prompt_with(texts)`, with `texts` clipped to ONE shared length so that the prompt
    is at most `room` tokens — the context less what the caller keeps for its answer; a
    text shorter than that length stays whole. When even the floor length does not fit,
    the floor-length prompt comes back with `fits` False and the caller decides (§11.1).
    `room` None (the context is unknown): nothing is cut."""
    prompt = prompt_with(texts)
    if room is None:
        return _Fit(prompt=prompt, tokens=0, counted=False, fits=True)
    count = _token_counter(client)
    cap: int | None = None
    for _ in range(MAX_FIT_ROUNDS):
        tokens, counted = count(prompt)
        if tokens <= room or cap == MIN_CUT_CHARS:
            break
        clipped = _clipped(texts, cap)
        cut = math.ceil((tokens - room) * len(prompt) / tokens)
        cap = _shared_cap([len(text) for text in texts],
                          sum(len(text) for text in clipped) - cut)
        prompt = prompt_with(_clipped(texts, cap))
    else:
        tokens, counted = count(prompt)
    return _Fit(prompt=prompt, tokens=tokens, counted=counted, fits=tokens <= room)


def _clipped(texts: Sequence[str], cap: int | None) -> list[str]:
    return [text if cap is None or len(text) <= cap else f"{text[:cap].rstrip()}…"
            for text in texts]


def _shared_cap(lengths: Sequence[int], budget: int) -> int:
    """The largest length every text may keep so that, clipped to it with its "…", the
    texts total at most `budget` characters. Never below `MIN_CUT_CHARS`."""
    def total(cap: int) -> int:
        return sum(min(length, cap) + (length > cap) for length in lengths)

    low, high = MIN_CUT_CHARS, max([MIN_CUT_CHARS, *lengths])
    while low < high:
        middle = (low + high + 1) // 2
        if total(middle) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def _token_counter(client) -> Callable[[str], tuple[int, bool]]:
    """Counts with the text server when the client can (`text_tokens`), else from
    characters; the flag says which. The first failure or missing answer switches to the
    estimate for good: a server that could not count once is not asked on every round."""
    server = getattr(client, "text_tokens", None)

    def count(text: str) -> tuple[int, bool]:
        nonlocal server
        if server is not None:
            try:
                tokens = server(text)
            except Exception as error:  # noqa: BLE001 - the estimate is the fallback
                logger.warning("the text server could not count the story prompt (%s); "
                               "estimating it from its characters", error)
                server = None
            else:
                if type(tokens) is int and tokens > 0:
                    return tokens, True
                server = None
        # Rounded UP: a whole-token estimate must never round a prompt under the room.
        return math.ceil(len(text) / CHARS_PER_TOKEN), False

    return count


# Sentence boundaries for the cut. Deterministic on purpose: splitting prose is
# arithmetic, and a model asked to "return the sentences" returns them changed.
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]*", re.DOTALL)
# A passage is a BEAT of the film — one photograph is on screen for exactly as long as
# it is spoken — so a four-word sentence is a cut every two seconds. Measured on a real
# film: 109 words came back as 15 sentences, which is a cut every seven words and reads
# as a stutter. Short sentences are joined until a passage is worth holding a picture
# for; the story keeps its own punctuation, only the CUTTING is coarser.
_MIN_SENTENCE_CHARS = 45


def sentences(text: str, at_least: int = 0) -> list[str]:
    """The story, split into the passages a film can cut on.

    A join STOPS once the passage is long enough. Because a passage is what carries a
    photograph, the story is never cut into fewer than `at_least` passages while it has
    sentences to spare: every photograph should have one to be matched to (§11.1).
    """
    parts = [part.strip() for part in _SENTENCE.findall(text) if part.strip()]
    groups: list[list[str]] = []
    for part in parts:
        if groups and len(" ".join(groups[-1])) < _MIN_SENTENCE_CHARS:
            groups[-1].append(part)
        else:
            groups.append([part])
    # A short last sentence is a cut two seconds before the end; it closes the passage
    # before it instead.
    if len(groups) > 1 and len(" ".join(groups[-1])) < _MIN_SENTENCE_CHARS:
        groups[-2].extend(groups.pop())
    # Fewer passages than photographs: undo the longest joins first.
    while len(groups) < at_least:
        joined = [i for i, group in enumerate(groups) if len(group) > 1]
        if not joined:
            break
        at = max(joined, key=lambda i: len(" ".join(groups[i])))
        group = groups[at]
        half = len(group) // 2
        groups[at:at + 1] = [group[:half], group[half:]]
    return [" ".join(group) for group in groups][:MAX_PASSAGES]


# --- keeping the story honest, BEFORE any photograph is attached to it ---------------
#
# Both repairs work on the prose, not on the finished film: a sentence is a sentence
# until stage 2 gives it a picture, so length and note coverage are fixed while the
# story is still just words.

# Asking for more words does not get more words. Measured: the band was raised from
# 55-75 to 115-135 and gemma wrote 45, then 60 — a film that stopped talking twenty
# seconds in. A SHORT, CONCRETE follow-up does work: it is shown the story it already
# wrote and asked to carry it on and END it.
_EXPAND_PROMPT = {
    "ru": ("Вот рассказ, который читают за кадром в фильме про этот день "
           "({title}):\n\n{story}\n\nЧТО ЕЩЁ ИЗВЕСТНО ПРО ЭТОТ ДЕНЬ:\n{digest}\n\n"
           "Рассказ обрывается слишком рано. Допиши ещё {count} предложения, которые "
           "ПРОДОЛЖАЮТ и ЗАКАНЧИВАЮТ эту историю — что было дальше и чем всё "
           "кончилось. Не повторяй уже сказанное и не описывай фотографии. {voice} "
           'Пиши по-русски, живым языком. Верни JSON: {{"story": "..."}}'),
    "en": ("Here is the narration of a film about this day ({title}):\n\n{story}\n\n"
           "WHAT ELSE IS KNOWN ABOUT THE DAY:\n{digest}\n\n"
           "The story stops too early. Write {count} more sentences that CARRY IT ON "
           "and END it — what happened next and how it finished. Do not repeat what is "
           "already said and do not describe photographs. {voice} Write in English. "
           'Return JSON: {{"story": "..."}}'),
}
# The follow-up of a film over more than one day: the same ask, never about one day (§11.1).
_EXPAND_SPAN_PROMPT = {
    "ru": ("Вот рассказ, который читают за кадром в фильме об этом воспоминании "
           "({title}). {when}\n\n{story}\n\nЧТО ЕЩЁ ИЗВЕСТНО:\n{digest}\n\n"
           "Рассказ обрывается слишком рано. Допиши ещё {count} предложения, которые "
           "ПРОДОЛЖАЮТ и ЗАКАНЧИВАЮТ эту историю — что было дальше и чем всё "
           "кончилось. Не повторяй уже сказанное, не описывай фотографии и не выдавай всё "
           "за один день. {voice} "
           'Пиши по-русски, живым языком. Верни JSON: {{"story": "..."}}'),
    "en": ("Here is the narration of a film about this memory ({title}). {when}\n\n"
           "{story}\n\nWHAT ELSE IS KNOWN:\n{digest}\n\n"
           "The story stops too early. Write {count} more sentences that CARRY IT ON "
           "and END it — what happened next and how it finished. Do not repeat what is "
           "already said, do not describe photographs and never make it all one day. "
           "{voice} Write in English. "
           'Return JSON: {{"story": "..."}}'),
}
# The follow-up keeps the story's own voice, so its second half does not turn into an
# outside viewer (§11.1). The second part names the teller, when there is one.
_EXPAND_VOICE = {
    "ru": ("Продолжай от первого лица, тем же голосом.", " Ты — {name}."),
    "en": ("Carry on in the first person, in the same voice.", " You are {name}."),
}
_STORY_SCHEMA_TEXT: dict = {
    "type": "object", "properties": {"story": {"type": "string"}}, "required": ["story"],
}
# Below this share of the band's floor the film is not a short story, it is a trailer —
# the point at which the follow-up is worth its ten seconds.
SHORT_ENOUGH_TO_EXTEND = 0.8


def _long_enough(client, model: str, told: list[str], title: str, digest: str,
                 language: str, low: int, teller: str, span: str = "") -> list[str]:
    """A film that stops talking twenty seconds in is a clip, not a short film.

    The narration decides the runtime (§11.1), so a story far short of its own word band
    IS a short film — and the band cannot be enforced by asking for it.
    """
    words = sum(len(text.split()) for text in told)
    if not told or words >= low * SHORT_ENOUGH_TO_EXTEND:
        return told
    logger.info("the story is %d words against a floor of %d; asking for more",
                words, low)
    return _expand(client, model, told, title, digest, language, low, teller=teller,
                   span=span)


def _enough_passages(client, model: str, told: list[str], title: str, digest: str,
                     language: str, photos: int, teller: str, span: str = "") -> list[str]:
    """A photograph needs a passage to be shown, so a story with fewer sentences than the
    memory has photographs is asked for the missing ones (§11.1). A longer story is the
    price of giving every picture its chance, and it is paid."""
    if not told or len(told) >= photos:
        return told
    logger.info("the story has %d passages for %d photographs; asking for more",
                len(told), photos)
    return _expand(client, model, told, title, digest, language, 0,
                   count=photos - len(told), teller=teller, span=span)


def _expand(client, model: str, told: list[str], title: str, digest: str,
            language: str, wanted: int, count: int | None = None,
            teller: str = "", span: str = "") -> list[str]:
    """One follow-up call for more story. Returns what it had if it cannot be had.

    `count` is how many sentences to ask for; without it, enough to reach `wanted`
    words. A sentence with a problem of `story_problems` is dropped, as a repeat is."""
    prompts = _EXPAND_SPAN_PROMPT if span else _EXPAND_PROMPT
    template = prompts.get(language, prompts[DEFAULT])
    words = sum(len(text.split()) for text in told)
    voice, named = _EXPAND_VOICE.get(language, _EXPAND_VOICE[DEFAULT])
    prompt = template.format(story=" ".join(told), title=title, digest=digest or "-",
                             count=count or max(2, min(6, (wanted - words) // 20)),
                             voice=voice + (named.format(name=teller) if teller else ""),
                             when=_when(span, language))
    try:
        payload = _loads(client.text_complete(
            model, [{"role": "user", "content": prompt}],
            json_schema=_STORY_SCHEMA_TEXT, temperature=0.85, max_tokens=800,
        ))
    except Exception:
        logger.exception("extending the story failed")
        return told
    more = str(payload.get("story") or "").strip()
    if not more or not _is_in_language(more, language):
        logger.warning("the story pass would not extend a %d-word film", words)
        return told
    # "Do not repeat what is already said" is an instruction, not a guarantee — it
    # handed back sentences of its own story word for word. So repeats are DROPPED.
    # Containment, not equality: sentences are MERGED into beats, so a repeat can arrive
    # glued to a new sentence ("Мы приехали. Вечер закончился тихо.") and an equality
    # check would let it through.
    said = [_normalised(text) for text in told]
    extra = []
    for text in sentences(more, at_least=count or 0):
        key = _normalised(text)
        if any(key in seen or seen in key for seen in said):
            logger.info("dropped a repeated sentence from the extension: %r", text[:60])
            continue
        if story_problems(text, language, span=span):
            logger.info("dropped an extension sentence that fails the story check: %r",
                        text[:60])
            continue
        said.append(key)
        extra.append(text)
    if not extra:
        return told
    logger.info("extended the story from %d to %d sentences", len(told),
                len(told) + len(extra))
    return (told + extra)[:MAX_PASSAGES]


def _normalised(text: str) -> str:
    """A sentence's identity for repeat-detection: words only, case and punctuation
    dropped, so "Обе смотрели в объектив." and "обе смотрели в объектив" are one."""
    return " ".join(re.findall(r"\w+", text.lower()))


# Our OWN position marker, written by `notes.notes_for_prompt` — not the viewer's words.
# Reading it back is not the keyword-matching this module refuses to do (§11.3): it is
# parsing something we generated, to recover where the viewer was standing.
_SHARE_MARKER = re.compile(r"about (\d+)% of the way through")
_BRACKET = re.compile(r"\[[^\]]*\]")

# The ONE-SENTENCE rewrite, in the film's own language. Composing a whole story around a
# fact is what the big prompt failed at; rewriting a single sentence to carry that fact
# is a task a 2B model does well.
_WEAVE_PROMPT = {
    "ru": ("Ты переписываешь ОДНО предложение закадрового текста.\n\n"
           "ПРЕДЛОЖЕНИЕ: {passage}\n\n"
           "ФАКТ, который человек рассказал про этот момент: {note}\n\n"
           "Перепиши это предложение так, чтобы оно рассказывало этот факт. Пиши "
           "по-русски, 1-2 коротких предложения, живым языком, от лица человека, "
           'который это помнит. Верни JSON: {{"text": "..."}}'),
    "en": ("You are rewriting ONE sentence of a film's narration.\n\n"
           "SENTENCE: {passage}\n\n"
           "WHAT THE PERSON SAID ABOUT THIS MOMENT: {note}\n\n"
           "Rewrite the sentence so that it tells this. Write in English, one or two "
           "short sentences, in the first person, as someone who was there. Return JSON: "
           '{{"text": "..."}}'),
}
_WEAVE_SCHEMA: dict = {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
}


def _weave(client, model: str, passage: str, note: str, language: str) -> str:
    """Rewrite one sentence so it carries one note. "" when it could not be done."""
    template = _WEAVE_PROMPT.get(language, _WEAVE_PROMPT[DEFAULT])
    try:
        payload = _loads(client.text_complete(
            model,
            [{"role": "user", "content": template.format(passage=passage, note=note)}],
            json_schema=_WEAVE_SCHEMA, temperature=0.7, max_tokens=300,
        ))
    except Exception:
        logger.exception("weaving a note into its sentence failed")
        return ""
    text = str(payload.get("text") or "").strip()
    return text if text and _is_in_language(text, language) else ""


def _with_uncovered(client, model: str, told: list[str], notes: str,
                    language: str) -> list[str]:
    """THE VIEWER'S WORDS GO IN THE FILM, whether or not the model would write them.

    Asking twice is not a guarantee, and it was measured not to be one: gemma dropped
    the same note through a raised word budget, an explicit complaint on retry, and a
    schema field that forced one entry per note. So anything still uncovered is either
    WOVEN into the sentence at its position by one small call, or — if even that fails —
    inserted there verbatim. A sentence that reads a little flat is worth more than one
    that is missing.

    A `[bracket]` is an instruction and is never narrated (§11.3), so it is stripped;
    and a note not written in the film's language is left alone rather than fed to a
    voice that would read it phonetically.
    """
    missing = uncovered_notes(" ".join(told), notes)
    if not missing or not told:
        return told
    for line in missing:
        marker, _, text = line.partition("] ")
        text = _BRACKET.sub(" ", text).strip()
        if not text or not _is_in_language(text, language):
            logger.warning("cannot carry a note the film's language cannot speak: %r",
                           line[:80])
            continue
        share = _SHARE_MARKER.search(marker)
        at = (min(max(int(share.group(1)), 0), 100) / 100.0) if share else 1.0
        index = min(round(at * len(told)), len(told))
        target = min(index, len(told) - 1)
        woven = _weave(client, model, told[target], text, language)
        if woven and not uncovered_notes(woven, line):
            told = [*told[:target], woven, *told[target + 1:]]
            logger.info("wove a note into sentence %d: %r", target, woven[:60])
            continue
        # A note is typed without punctuation as often as not, and a passage that does
        # not close runs into the next one — both in the split and in the voice, which
        # then reads two thoughts as one breath.
        if text[-1] not in ".!?…":
            text += "."
        told = [*told[:index], text, *told[index:]]
        logger.info("inserted a note verbatim at sentence %d: %r", index, text[:60])
    return told[:MAX_PASSAGES]


def _in_place(told: list[str], notes: str) -> list[str]:
    """MOVE a sentence that carries a note to where the note was written.

    Coverage and placement are different failures and the second is easy to miss: every
    note is in the story, so nothing looks wrong, and the person hears their remark
    about the middle of the evening read out over the closing shot.

    The old pipeline noticed this and asked the model to try again. It does not need
    asking: the note says where it belongs and the sentence carrying it is known, so the
    sentence is simply moved. Measured in SHARES of the film, because the new cut is a
    different length from the one they were watching.
    """
    if not told or not notes:
        return told
    for line in notes.splitlines():
        marker, _, prose = line.partition("] ")
        share = _share(marker)
        if share is None or not prose.strip():
            continue
        words = re.findall(r"\w{5,}", prose.lower())
        found = [i for i, text in enumerate(told)
                 if any(word[:6] in text.lower() for word in words)]
        if not found:
            continue                     # not there at all — coverage catches that
        at = found[0]
        landed = (at + 0.5) / len(told)
        if abs(landed - share) <= _PLACEMENT_TOLERANCE:
            continue
        wanted = min(round(share * len(told)), len(told) - 1)
        sentence = told.pop(at)
        told.insert(wanted, sentence)
        logger.info("moved a note's sentence from %d%% to %d%% of the story",
                    round(landed * 100), round(share * 100))
    return told


def _translate_text(client, model: str, text: str, language: str) -> str:
    """The story, in the film's language. "" when it could not be translated."""
    name = _LANGUAGE_NAME.get(language, _LANGUAGE_NAME[DEFAULT])
    try:
        payload = _loads(client.text_complete(
            model,
            [{"role": "user", "content":
              f"Translate into {name}. Translate faithfully and naturally — this is "
              f'read aloud. Return JSON: {{"story": "..."}}\n\n{text}'}],
            json_schema=_STORY_SCHEMA_TEXT, temperature=0.2, max_tokens=MAX_OUTPUT_TOKENS,
        ))
    except Exception:
        logger.exception("translating the story failed")
        return ""
    out = str(payload.get("story") or "").strip()
    return out if out and _is_in_language(out, language) else ""


def uncovered_notes(narration: str, notes: str) -> list[str]:
    """The note lines whose content does not appear in the narration AT ALL.

    Telling a model that every note must be used is not the same as it using them, and
    the failure is silent: the film is fine, one thing the person said is simply gone.
    So the output is checked.

    Deliberately crude — any distinctive word of a note turning up anywhere counts as
    covered. The model paraphrases, reorders and translates, so anything stricter would
    fire constantly; this catches the case that actually happens, which is a note left
    out completely.
    """
    if not narration or not notes:
        return []
    body = narration.lower()
    missing = []
    for line in notes.splitlines():
        prose = line.split("] ", 1)[-1].strip()
        words = re.findall(r"\w{5,}", prose.lower())
        if words and not any(word[:6] in body for word in words):
            missing.append(line.strip())
    return missing


# How far a note's words may sit from where the note was written, as a share of the
# film, before it counts as misplaced. A quarter of the film is generous — the story
# reorganises — but it catches the failure that happens, which is a note appended to
# the end because the retry only asked for it to be INCLUDED.
_PLACEMENT_TOLERANCE = 0.22


def misplaced_notes(story: "Story", notes: str) -> list[str]:
    """Note lines whose words landed far from where the note was written.

    Coverage and placement are different failures and the second is easy to miss:
    every note is in the story, so nothing looks wrong, and the person hears their
    remark about the middle of the evening read out over the closing shot.

    Measured in SHARES of the film rather than seconds, because the new cut is a
    different length from the one they were watching.
    """
    if not story.script or not notes:
        return []
    passages = [text.lower() for _index, text in story.script]
    total = len(passages)
    late = []
    for line in notes.splitlines():
        marker, _, prose = line.partition("] ")
        share = _share(marker)
        if share is None or not prose.strip():
            continue
        words = re.findall(r"\w{5,}", prose.lower())
        found = [i for i, text in enumerate(passages)
                 if any(word[:6] in text for word in words)]
        if not found:
            continue                     # not there at all — coverage catches that
        landed = (min(found) + 0.5) / total
        if abs(landed - share) > _PLACEMENT_TOLERANCE:
            late.append(f"{line.strip()}\n     → you put this about "
                        f"{round(landed * 100)}% in; it belongs about "
                        f"{round(share * 100)}% in")
    return late


def _share(marker: str) -> float | None:
    """The `about NN% of the way through` out of a note's position marker."""
    match = re.search(r"about (\d+)% of the way through", marker)
    return int(match.group(1)) / 100 if match else None


def _asks_for_a_voice(notes: str) -> bool:
    """Whether any note carries a bracket at all.

    A bracket is an instruction (§11.3) and this is the whole of what code decides
    about one: that it is there. What it MEANS — a hoarse man, a bright chord, a
    glitch — is read by the model, in whatever wording and language it was typed.

    Only the note's own text counts. Each line opens with a POSITION marker that is
    itself in brackets — `[at 0:12, about 47% …]` — so a bare `"[" in notes` was true
    of every note ever written.
    """
    return any("[" in line.split("] ", 1)[-1] for line in notes.splitlines())


def _answered(story: "Story", notes: str, speakers: str) -> int:
    """How many of the things asked for this telling actually answered.

    Used only to compare a retry against its predecessor, so a second attempt that came
    back worse is discarded.
    """
    score = -len(uncovered_notes(story.narration, notes)) - len(misplaced_notes(story, notes))
    if _asks_for_a_voice(notes) and speakers and any(v.strip() for v in story.voices):
        score += 1
    return score


def _translate(client, model: str, story: Story, language: str) -> Story | None:
    """Translate a finished story into `language`. None when it cannot be done."""
    name = _LANGUAGE_NAME.get(language, _LANGUAGE_NAME[DEFAULT])
    cards = [text for _, text in story.cards]
    prompt = (
        f"Translate into {name}. Return JSON with two keys: \"narration\" (the "
        f"translation of the text below) and \"cards\" (a list of {len(cards)} "
        f"strings, the translations of the card texts, in order).\n"
        f"Translate faithfully and naturally — this is read aloud.\n\n"
        f"TEXT:\n{story.narration}\n\nCARDS:\n"
        + "\n".join(f"{i + 1}. {text}" for i, text in enumerate(cards))
    )
    schema = {
        "type": "object",
        "properties": {
            "narration": {"type": "string"},
            "cards": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["narration", "cards"],
    }
    try:
        payload = _loads(
            client.text_complete(model, [{"role": "user", "content": prompt}],
                                 json_schema=schema, temperature=0.2, max_tokens=2000)
        )
    except Exception:
        logger.exception("translation pass failed")
        return None
    narration = str(payload.get("narration") or "")
    if not narration or not _is_in_language(narration, language):
        return None
    texts = payload.get("cards")
    if isinstance(texts, list) and len(texts) == len(story.cards):
        cards = tuple((index, str(text))
                      for (index, _), text in zip(story.cards, texts))
    else:
        cards = story.cards
    return replace(story, narration=narration, cards=cards)


def _attempt(client, model, title, description, edit, shots, language, digest="",
             notes="", directions="", speakers="", *, insist: bool,
             context_tokens: int | None = None,
             told: list[str] | None = None, idea: str = "") -> Story:
    prompt = _prompt(client, title, description, edit, shots, language, digest, notes,
                     directions, speakers, insist=insist,
                     context_tokens=context_tokens, told=told, idea=idea)
    # No prompt: it cannot fit with room for its answer, and `_prompt` said so. The told
    # story then stands without cards or a cast, as for a failed call.
    payload = {}
    if prompt is not None:
        try:
            raw = client.text_complete(
                model,
                [{"role": "user", "content": prompt}],
                json_schema=(STORY_SCHEMA
                             | {"required": [*STORY_SCHEMA["required"], "music_asked"]}
                             if idea else STORY_SCHEMA),
                temperature=0.8,
                max_tokens=MAX_OUTPUT_TOKENS,
            )
            payload = _loads(raw)
        except Exception:  # a wordless film beats no film
            logger.exception("story pass failed; falling back to a wordless film")
            payload = {}
    if not isinstance(payload, dict):
        payload = {}
    script, voices, matched = _script(payload.get("script"), len(edit.shots), told)
    # `narration` is what the story SAYS; it is the script joined, so the two can never
    # disagree — and with a story already written, the words are ours, not the model's.
    narration = (" ".join(text for _, text in script) if script
                 else " ".join(told or []) or str(payload.get("narration") or ""))
    return Story(
        narration=narration,
        cards=_cards(payload.get("cards"), len(script)),
        music_prompt=str(payload.get("music_prompt") or "") or _fallback_music(title),
        script=script,
        narrator=str(payload.get("narrator") or "").strip(),
        voices=voices,
        score=_score(payload.get("score"), len(script)),
        matched=matched,
        music_asked=str(payload.get("music_asked") or "").strip() if idea else "",
    )


# More passages than this and the picture is changing faster than anyone can follow.
# It is the director's `max_shots`, so the cap is never what drops a photograph the
# director kept (§11.1).
MAX_PASSAGES = 40


def _script(
    raw, shot_count: int, told: list[str] | None = None,
) -> tuple[tuple[tuple[int, str], ...], tuple[str, ...], bool]:
    """Parse the story into `(photo index, what is said over it)` passages, each with its
    own speaker, and whether any came from the model's match.

    With `told`, the passages are in TOLD ORDER: passage `i` is sentence `i`, whatever
    order the model listed them in. Each item is parsed once — its sentence, its
    photograph and its voice — so a voice can never slide onto another sentence. An
    item is accepted when it names a sentence not yet given and a photograph that
    exists; the first accepted one for a sentence wins.

    The story is the first citizen, so this deliberately does NOT require every
    photograph to be used, nor forbid one from being used twice: a passage that returns
    to a face already seen is a thing films do. Only the words are mandatory.

    The speaker names are NOT validated here — `feed/build.py` runs every one through
    `voice.resolve` against the catalog, because this module has no business knowing
    which speakers exist.
    """
    if told is not None:
        # A story already written: the model only says which photograph and which voice
        # go with each numbered sentence.
        photos: dict[int, int] = {}
        cast: dict[int, str] = {}
        for item in raw[:MAX_PASSAGES] if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                which = int(item["sentence"]) - 1
                index = int(item["shot"]) - 1
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= which < len(told) and which not in photos and 0 <= index < shot_count:
                photos[which] = index
                cast[which] = str(item.get("voice") or "").strip()
        if not photos:
            # Nothing to match from. Laid out evenly, and marked as such, because an even
            # layout is always in the memory's order and must not pass for a real match.
            return _even(told, shot_count), ("",) * len(told), False
        # EVERY SENTENCE IS IN THE FILM. One the matching call forgot is not dropped — the
        # story was already written; it just needs a picture: the one before it, or for an
        # opening sentence the first one the model did place.
        previous = photos[min(photos)]
        placed: list[tuple[int, str]] = []
        for which, text in enumerate(told):
            previous = photos.get(which, previous)
            placed.append((previous, text))
        return tuple(placed), tuple(cast.get(i, "") for i in range(len(told))), True
    if not isinstance(raw, list):
        return (), (), False
    passages: list[tuple[int, str]] = []
    voices: list[str] = []
    for item in raw[:MAX_PASSAGES]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        try:
            index = int(item["shot"]) - 1
        except (KeyError, TypeError, ValueError):
            index = -1
        # A bad index keeps its text and holds the previous picture — losing a line of
        # the story would be much worse than holding a shot a moment longer.
        if not 0 <= index < shot_count:
            index = passages[-1][0] if passages else 0
        passages.append((index, text))
        voices.append(str(item.get("voice") or "").strip())
    return tuple(passages), tuple(voices), bool(passages)


def _even(told: list[str], shot_count: int) -> tuple[tuple[int, str], ...]:
    """Sentences laid over the photographs in order — the fallback when the matching
    call gives nothing usable. Every sentence still gets a picture."""
    if not told:
        return ()
    return tuple((min(int(i * shot_count / len(told)), max(shot_count - 1, 0)), text)
                 for i, text in enumerate(told))


def _cards(raw, passage_count: int) -> tuple[tuple[int, str], ...]:
    """Parse the title cards, dropping anything malformed rather than failing.

    The model is asked for 1-based sentence numbers because that is how the prompt
    lists them; they are converted to 0-based passages here so nothing downstream has
    to remember. A sentence past the last passage is dropped."""
    if not isinstance(raw, list):
        return ()
    cards: list[tuple[int, str]] = []
    for item in raw[:MAX_TITLE_CARDS]:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item["sentence"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        text = str(item.get("text") or "").strip()
        if text and 0 <= index < passage_count:
            cards.append((index, text))
    return tuple(cards)


def _score(raw, passage_count: int) -> tuple[tuple[int, str], ...]:
    """Parse the score plan, dropping anything malformed rather than failing.

    1-based in (that is how the prompt numbers passages), 0-based out. A change pointing
    past the end of the script is dropped rather than clamped: the model meant a passage
    that does not exist, so where it wanted the music to turn is not known.
    """
    if not isinstance(raw, list):
        return ()
    changes: dict[int, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item["from"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        brief = str(item.get("brief") or "").strip()
        if brief and 0 <= index < passage_count:
            changes.setdefault(index, brief)
    return tuple(sorted(changes.items())[:MAX_SCORE_SECTIONS])


def _loads(raw: str) -> dict:
    """Parse the model's JSON, tolerating what small models actually emit.

    gemma wraps its answer in a ```json fence often enough that a bare `json.loads`
    throws, and the whole story is then discarded — which shows up as a film with no
    narration and therefore no voice, with nothing to indicate why. Strip the fence,
    and failing that take the outermost {...} block.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    return payload if isinstance(payload, dict) else {}


def _fallback_music(title: str) -> str:
    """Kept for callers with no signals. `feed/build.py` uses `mood.music_prompt`,
    which matches the DAY — one generic sentence over a birthday is the funeral-music
    bug (§11.1)."""
    return f"{title}. {_MUSIC_TAIL}".strip()


def brief_chars(shot_count: int, fixed_chars: int, context_tokens: int | None) -> int | None:
    """How many characters each photograph's brief may spend, or None for no limit.

    Everything else in the prompt is already written by the time this is asked, so the
    listing gets what is left of the server's context after the answer is reserved —
    shared equally, because no photograph is more worth describing than another.
    """
    if not context_tokens:
        return None
    room = ((context_tokens - RESERVED_TOKENS) * CHARS_PER_TOKEN - fixed_chars
            - shot_count * LINE_OVERHEAD_CHARS)
    return max(MIN_BRIEF_CHARS, int(room // max(1, shot_count)))


def _listing(texts: list[str], shot_count: int, cap: int | None) -> str:
    """The numbered photo lines. NUMBERING IS THE CONTRACT — the story answers with
    `shot` numbers — so a brief that does not fit is clipped, never dropped."""
    lines = []
    for index in range(shot_count):
        text = texts[index] if index < len(texts) and texts[index] else ""
        if cap is not None and len(text) > cap:
            text = text[:cap].rstrip() + "…"
        lines.append(f"{index + 1}. {text or f'(shot {index + 1})'}")
    return "\n".join(lines)


def dress_reserved_tokens(passages: int) -> int:
    """The tokens the dress prompt leaves free for a story of `passages` passages: its
    estimated answer plus the chat template, never more than the story's own reserve
    (§11.1)."""
    return min(RESERVED_TOKENS,
               DRESS_ANSWER_BASE_TOKENS + DRESS_ANSWER_TOKENS_PER_PASSAGE * passages
               + CHAT_TEMPLATE_TOKENS)


def _prompt(
    client, title: str, description: str, edit: Edit, shots: list[str] | None,
    language: str, digest: str = "", notes: str = "", directions: str = "",
    speakers: str = "", *, insist: bool = False, context_tokens: int | None = None,
    told: list[str] | None = None, idea: str = "",
) -> str | None:
    """The story prompt, CUT TO FIT the server's context (§11.1), or None when the server
    counts even the shortest form over the room for the answer.

    The description, the idea, the digest, each photograph's brief and each told
    sentence can be clipped, to one shared length; the title, the notes, the directions
    and the cast list cannot. Numbering is the contract, so a brief or a sentence is
    clipped, never dropped. When only the ESTIMATE says even the shortest form does not
    fit, nothing but the photo listing is clipped and the prompt is sent.
    """
    texts = shots or [shot.line for shot in edit.shots]
    briefs = [texts[index] if index < len(texts) else "" for index in range(len(edit.shots))]

    def prompt_with(cuttable: Sequence[str]) -> str:
        description, idea, digest, *rest = cuttable
        return _assemble(title, description, edit, language, digest, notes, directions,
                         speakers, listing=_listing(rest[:len(briefs)], len(briefs), None),
                         insist=insist, told=rest[len(briefs):], idea=idea)

    reserved = dress_reserved_tokens(len(told or edit.shots))
    fit = _fitted(client, prompt_with, [description, idea, digest, *briefs, *(told or [])],
                  context_tokens - reserved if context_tokens else None)
    if fit.fits:
        return fit.prompt
    if fit.counted:
        logger.error(
            "the dressing prompt is %d tokens against a %d-token context with %d kept "
            "for the answer, and nothing more can be cut: it is not sent",
            fit.tokens, context_tokens, reserved,
        )
        return None
    # Over only by the ESTIMATE, which errs high, and this answer is short (numbers, a
    # few cards): sent, as before the check existed. Refusing here undressed every
    # memory on a 4096 context whenever the server could not count, and a floor-cut
    # prompt cut the idea and the story it is asked to dress. So only the listing is
    # clipped, to its share of what is left; every other text goes whole.
    fixed = _assemble(title, description, edit, language, digest, notes, directions,
                      speakers, listing="", insist=insist, told=told, idea=idea)
    cap = brief_chars(len(briefs), len(fixed), context_tokens)
    prompt = prompt_with([description, idea, digest, *_clipped(briefs, cap), *(told or [])])
    logger.warning(
        "the dressing prompt is ~%d estimated tokens against a %d-token context with %d "
        "kept for the answer; the server could not count it, so it is sent anyway",
        _estimated_tokens(prompt), context_tokens, reserved,
    )
    return prompt


def _estimated_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN)


def _assemble(
    title: str, description: str, edit: Edit, language: str, digest: str, notes: str,
    directions: str, speakers: str, *, listing: str, insist: bool,
    told: list[str] | None = None, idea: str = "",
) -> str:
    name = _LANGUAGE_NAME.get(language, _LANGUAGE_NAME[DEFAULT])
    told = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(told or []))
    minutes = max(1, round(edit.seconds / 60))
    # A chosen narrator reads every passage, so only a film with speakers casts from a
    # bracket (§11.1).
    bracket_voice = (
        ": '[страшным хриплым голосом]' asks for a frightening, hoarse, male delivery, "
        "so cast a speaker like that for THAT passage." if speakers else
        ". The narrator was chosen by the person and reads ALL passages, so a bracket "
        "about the voice casts no one.")
    # The language demand goes FIRST and is repeated at the end: buried in the middle
    # of a long prompt, a small model drops it and answers in English.
    header = f"Write every word of your answer in {name}.\n\n"
    if insist:
        header = (
            f"CRITICAL: your previous answer was NOT in {name}. Write EVERY word — the "
            f"narration and every card — in {name} and nothing else. Do not translate "
            f"at the end; think and write in {name} from the first word.\n\n"
        )
    return (
        header
        + "You are writing the narration for a short film made from one person's own "
        "photographs. It is their memory, told in the first person by someone who was "
        "there.\n\n"
        f"Memory: {title}\n"
        f"What they said about it: {description}\n"
        f"Runtime: about {minutes} minute(s), {len(edit.shots)} shots.\n\n"
        # THE FILM'S IDEA, above the notes and every label: the person's own word on what
        # this film is (§11.1).
        + (f"### THE FILM'S IDEA — FROM THE PERSON WHOSE MEMORY THIS IS\n"
           f"{idea}\n"
           f"This idea decides the plot, the angle and the tone of the film. It outranks "
           f"the memory's title and description and every label below. A fact it states "
           f"is true. The words are already written; follow the idea in the cards, the "
           f"voices and the music.\n\n"
           if idea else "")
        # FIRST, above every machine label: the viewer's own words, typed while
        # watching an earlier cut at the second of the film they belong to (§11.3).
        # Position matters as much as content — a note is a person pointing at a
        # moment, and answering it somewhere else answers nothing.
        + (f"### WHAT THE PERSON WHOSE MEMORY THIS IS TOLD YOU — READ THIS FIRST\n"
           f"They wrote these while watching an earlier cut of this film. This is "
           f"TESTIMONY: every label further down is a machine's guess, and this is the "
           f"only thing here that comes from someone who was actually there. It "
           f"outranks all of it, including the memory's own title and description.\n"
           f"**EACH NOTE IS A FACT ABOUT THE WHOLE MEMORY, NOT A LINE TO INSERT.**\n"
           f"This is the part that is usually got wrong. If they wrote 'this is "
           f"Julia' over photograph 3, then the woman in photograph 3 IS Julia — for "
           f"the entire film. Name her in the passage about photograph 3, name her "
           f"again wherever that photograph comes back, name her in any OTHER "
           f"photograph that is plainly the same person, and name her in passages "
           f"BEFORE that point too, because you now know who she is while you are "
           f"writing them. Rewriting one sentence around the timestamp and leaving her "
           f"'a woman' everywhere else is exactly the failure this instruction "
           f"exists to prevent.\n"
           f"The same holds for anything else they tell you: a place, a relationship, "
           f"a date, what was actually happening. Learn it, then write the whole story "
           f"as someone who knew it all along.\n\n"
           f"RULES, and they are not optional:\n"
           f"- EVERY note must be reflected in the narration. Not summarised at the "
           f"end, not implied — actually said.\n"
           f"- THE WORD COUNT BELOW ALREADY PAYS FOR THEM. It was raised by 30 words "
           f"for every note you were given, so writing them in fully is what the "
           f"length is FOR — never leave one out to stay short.\n"
           f"- ANYTHING IN [SQUARE BRACKETS] IS AN INSTRUCTION, NOT A SENTENCE. Never "
           f"narrate it — obey it. It may be in either language, in any wording"
           f"{bracket_voice} A bracket about "
           f"the music belongs in `music_prompt`; one about the picture or its length "
           f"is handled elsewhere and you may ignore it.\n"
           f"- Each is marked with where in the film it was written and WHICH "
           f"PHOTOGRAPH was on screen at the time. That photograph is what the note is "
           f"ABOUT. Its position is where the fact first matters most, not the only "
           f"place it may appear.\n"
           f"- **THEY ARE LISTED IN ORDER, AND THAT ORDER IS THE ORDER OF THE DAY.** "
           f"Whatever a note at 0:07 describes happened BEFORE what a note at 0:11 "
           f"describes. Your passages must follow the same sequence: cover the first "
           f"note, then the second, then the third. Telling the fourth and fifth and "
           f"then doubling back to the third makes the story contradict itself, and it "
           f"is the single most obvious way to get this wrong.\n"
           f"- Where a note CONTRADICTS a label or a caption below, the note is right "
           f"and the label is wrong. Say what they said, and stop using the label's "
           f"word for it anywhere in the film.\n"
           f"- They may be in any language, often not the film's. Translate what they "
           f"MEAN into {name} and write it in your own prose — never quoted raw, never "
           f"listed, never in brackets.\n"
           f"{notes}\n\n"
           if notes else "")
        # The whole memory before the individual pictures. A writer shown only three
        # captions writes three captions; it has to know these are one snowy holiday
        # evening in Tbilisi before it can write about the EVENING (§11.1).
        + (f"WHAT THIS MEMORY IS, from the library's own labels:\n{digest}\n\n"
           if digest else "")
        + f"EACH PHOTOGRAPH — what is in it, then its labels, where and when it was "
        f"taken, and how it was shot:\n{listing}\n\n"

        # `[bracketed]` directions about HOW it should be told, as opposed to what
        # happened. Separated from the prose so neither is mistaken for the other.
        + (f"### HOW THEY ASKED FOR IT TO BE TOLD\n"
           f"These are INSTRUCTIONS, not events. Never narrate them; obey them.\n"
           f"A delivery named here is already being applied to the VOICE that reads "
           f"this — a narrator has been chosen to match it. Your job is to make the "
           f"WORDS fit that delivery too: a story to be read in a low, frightening "
           f"voice is written in shorter, darker sentences than the same story read "
           f"brightly, and handing that narrator cheerful prose wastes the choice.\n"
           f"{directions}\n\n" if directions else "")
        + (f"### THE STORY, ALREADY WRITTEN. These are its sentences, numbered. They "
           f"are FINAL — you are not rewriting them, you are giving each one a "
           f"photograph.\n{told}\n\n" if told else "")
        + f"Write ALL of your output in {name}.\n\n"
        "Return JSON with three keys:\n"
        '- "script": THE FILM. An ordered list of '
        '{"sentence": <1-based sentence number>, "shot": <1-based photograph number>} '
        "objects — EVERY sentence exactly once, in the order they are written.\n"
        "  `shot` is whichever photograph best ILLUSTRATES that sentence — it is on "
        "screen exactly while those words are spoken, so if the sentence mentions the "
        "cat, give it the cat's photograph.\n"
        '- "narration": leave it empty. The story above IS the narration.\n'
        + (f'- "narrator": WHO READS THIS FILM. One name from the list below, chosen '
           f"for the memory — the mood, the occasion, who is in it. This voice reads "
           f"every passage.\n"
           f'  A passage may ALSO carry its own "voice" (same list) — but only where '
           f"the viewer asked for one in their notes above. That passage alone is read "
           f"by it and the film returns to the narrator afterwards; the parts are "
           f"spoken separately and merged. Never restyle the whole film because one "
           f"note asked for one moment to sound different.\n"
           f"  THE VOICES YOU MAY CAST, and what each sounds like:\n{speakers}\n"
           f"  Use these names EXACTLY. Anything not on this list is discarded.\n"
           if speakers else "")
        + f'- "cards": at most {MAX_TITLE_CARDS} title cards for the WHOLE film, as '
        'objects {"sentence": <1-based sentence number>, "text": "..."}, each on the '
        "sentence where the film turns. These are chapter markers, not captions — a "
        "new place, a new part of the day — and every other sentence has no text at "
        "all. A few words each.\n"
        + ('- "score": WHERE THE MUSIC CHANGES. Two to four objects '
           '{"from": <1-based passage number>, "brief": "..."}, in order, the first '
           'one starting at passage 1. Each `brief` is one English sentence saying '
           'what the music BECOMES at that passage — the instrument, the tempo, the '
           'feeling — and they must differ from each other: an opening, a lift or a '
           'turn where the day changes, and an ending. This is what stops the film '
           'sounding like one loop under every photograph, so choose the passages '
           'where the story itself turns. English only, whatever the film\'s '
           'language, because the audio model reads nothing else.\n')
        + ('- "music_asked": what THE FILM\'S IDEA above asks of the music, as one '
           "English sentence naming the instruments, the tempo and the feeling; an empty "
           "string when the idea asks nothing of the music. English only.\n"
           if idea else "")
        + '- "music_prompt": one English sentence describing an instrumental score for '
        "this memory, for a text-to-audio model. **MATCH THE OCCASION AND THE MOOD "
        "GIVEN ABOVE.** A birthday is not scored like a funeral: name the tempo, the "
        "instruments and the feeling that actually fit — bright, fast and playful for "
        "a celebration; slow and spare for a quiet or sad one. Defaulting to 'warm "
        "ambient pads' over a party is the single worst thing you can do here. Always "
        "instrumental, no vocals. This key is the ONE exception — it is always "
        "English, because the audio model only understands English.\n\n"
        f"Reminder: every line of \"script\" and every card must be written in {name}."
    )
