"""A tribute: a funny, birthday-style memory about one person (design §11).

The person's face groups say which photos they are in; one model call writes the story,
and one more writes it in Russian. The tribute is stored as one more memory of kind
`tribute`, so it plays, takes notes and is retold like any memory.
"""

import json
import logging
import re
import sqlite3
from collections.abc import Callable, Sequence

from albums.compose import _LANGUAGE_NAMES, _complete, _ordered, _summarise, write_memory_text
from albums.memory_store import TRIBUTE_KIND, Memory
from feed.ideas import MAX_IDEA_CHARS, normalised
from feed.language import DEFAULT as DEFAULT_LANGUAGE
from feed.language import LANGUAGES as FILM_LANGUAGES
from inference.client import ChatMessage, InferenceClient
from ingest.people import Person, Relation, film_name, person_photos
from search.people import PersonPhotos

logger = logging.getLogger(__name__)

# The most photo lines that fit the smallest model context (albums/compose.py).
MAX_TRIBUTE_PHOTOS = 24
MIN_TRIBUTE_PHOTOS = 2

# The job's stages, in English; the page shows them in the UI language (§13.2).
CHOOSING = "Choosing the photos"
WRITING = "Writing the tribute"
TRANSLATING = "Writing it in Russian"
SUGGESTING = "Suggesting stories"
# How many tribute stories the review page is offered (§11).
SUGGESTED_PROMPTS = 3

# Short, with the tone FIRST: a small model obeys the opening lines and drops the rest
# (albums/compose.py).
_PROMPT = (
    "You are writing a TRIBUTE to {name} from photos of them — the kind of story friends "
    "tell at {name}'s birthday party. Make it FUNNY: playful, warm teasing, a little "
    "mischief, a big smile at the end. {name} is the hero of every line.\n"
    "You get one line per photo: id · date · place · what is in it · tags. ONLY WHAT IS "
    "REALLY THERE: invent no events, no other names and no birthday date. Never say "
    '"image", "photo", "picture" or "shows".\n'
    "Reply with ONLY one JSON object:\n"
    '{{"action":"answer","keep":true,"title":"short, funny, names {name}",'
    '"description":"2-4 short, funny sentences about {name}","drop_photo_ids":[],'
    '"order":[<photo ids>]}}\n'
    "order is the order the tribute is told in: list every photo id you keep, exactly "
    "once. drop_photo_ids holds only a photo that does not belong, usually none."
)


# A tribute about "me" (§11): the same funny story and the same rules, told by the person
# themselves. Its film is told by me too (feed/build.py).
_PROMPT_ME = (
    "You are {name}, writing a TRIBUTE to yourself from your own photos — the funny story "
    "you would tell about yourself at your own birthday party. Tell it in the first person "
    "('I', 'me', 'my'), as {name}. Never speak of {name} in the third person. Make it FUNNY: "
    "playful self-teasing, a little mischief, a big smile at the end. You are the hero of "
    "every line.\n"
    "You get one line per photo: id · date · place · what is in it · tags. ONLY WHAT IS "
    "REALLY THERE: invent no events, no other names and no birthday date. Never say "
    '"image", "photo", "picture" or "shows".\n'
    "Reply with ONLY one JSON object:\n"
    '{{"action":"answer","keep":true,"title":"short, funny, names {name}",'
    '"description":"2-4 short, funny sentences in the first person","drop_photo_ids":[],'
    '"order":[<photo ids>]}}\n'
    "order is the order the tribute is told in: list every photo id you keep, exactly "
    "once. drop_photo_ids holds only a photo that does not belong, usually none."
)


# The owner's story leads the writing call (§11): its plot and its tone win over the funny
# default, but the facts still come from the photos only.
_STORY_RULE = (
    "\nThe owner tells you the STORY TO TELL. Tell THAT story, in the tone it asks for; "
    "when it asks for no tone, keep it funny. Use only what the photos really show. Write "
    "the title and description in English, whatever language the story is in."
)

# The review page's suggestions (§11): a few different stories the owner can start from.
_SUGGEST_PROMPT = (
    "You suggest TRIBUTE stories about {name} from photos of them: different stories the "
    "owner could tell at {name}'s birthday party or any celebration. {name} is the hero.\n"
    "You get one line per photo: id · date · place · what is in it · tags. ONLY WHAT IS "
    "REALLY THERE: invent no events, no other names and no birthday date. Never say "
    '"image", "photo", "picture" or "shows".\n'
    "Write {count} different stories, each one or two short sentences, each with its own "
    "angle and tone. Write them in {language}.\n"
    "Reply with ONLY one JSON object:\n"
    '{{"action":"answer","prompts":["<a story>","<another story>","<a third story>"]}}'
)

_SUGGEST_PROMPT_ME = (
    "You are {name}, suggesting TRIBUTE stories about yourself from your own photos: "
    "different stories you could tell about yourself at your own birthday party. Write "
    "them in the first person ('I', 'me', 'my'), as {name}.\n"
    "You get one line per photo: id · date · place · what is in it · tags. ONLY WHAT IS "
    "REALLY THERE: invent no events, no other names and no birthday date. Never say "
    '"image", "photo", "picture" or "shows".\n'
    "Write {count} different stories, each one or two short sentences, each with its own "
    "angle and tone. Write them in {language}.\n"
    "Reply with ONLY one JSON object:\n"
    '{{"action":"answer","prompts":["<a story>","<another story>","<a third story>"]}}'
)


# A model may still start a story with a list label ("Story one:", "История первая —").
# Only an ordinal or a number counts as the label, so "История любви. Он…" stays whole.
_STORY_LABEL = re.compile(
    r"^(?:story|история)\s+"
    r"(?:\d+|one|two|three|first|second|third|перв(?:ая|ый|ое)|втор(?:ая|ой|ое)|трет(?:ья|ий|ье))"
    r"\s*[:.—–-](?:\s+|$)",
    re.IGNORECASE,
)


def tribute_photos(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list[int]:
    """The person's captioned photos for a tribute, oldest first: at most
    MAX_TRIBUTE_PHOTOS, spread evenly over all of them, the oldest and newest always in.
    The review page checks these first (§11)."""
    ordered = person_tribute_photos(conn, owner_id, person_id)
    if len(ordered) <= MAX_TRIBUTE_PHOTOS:
        return ordered
    last = len(ordered) - 1
    return [ordered[int(index * last / (MAX_TRIBUTE_PHOTOS - 1) + 0.5)]
            for index in range(MAX_TRIBUTE_PHOTOS)]


def person_tribute_photos(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list[int]:
    """Every captioned main photo of the person, oldest first: what the review page
    offers to choose from."""
    photo_ids = person_photos(conn, owner_id, person_id)
    captioned = {
        int(row["id"]) for row in conn.execute(
            "SELECT id FROM photos WHERE caption IS NOT NULL AND duplicate_of IS NULL"
            " AND id IN (SELECT value FROM json_each(?))",
            (json.dumps(photo_ids),),
        )
    }
    return [photo_id for photo_id in photo_ids if photo_id in captioned]


def suggest_tribute_prompts(
    conn: sqlite3.Connection,
    client: InferenceClient,
    model: str,
    owner_id: int,
    person: Person,
    photo_ids: Sequence[int],
    *,
    language: str,
    cancelled: Callable[[], bool] | None = None,
) -> list[str]:
    """Up to SUGGESTED_PROMPTS tribute stories about `person` from `photo_ids`, written in
    `language` by ONE model call. Empty when the call failed, was unusable or cancelled."""
    template = _SUGGEST_PROMPT_ME if person.relation is Relation.ME else _SUGGEST_PROMPT
    hero = film_name(person.name, person.nickname)
    messages: list[ChatMessage] = [
        {"role": "system",
         "content": template.format(name=hero, count=SUGGESTED_PROMPTS,
                                    language=_LANGUAGE_NAMES.get(language, "English"))},
        {"role": "user", "content": f"The hero: {hero}\n"
                                    + _summarise(conn, owner_id, list(photo_ids),
                                                 limit=MAX_TRIBUTE_PHOTOS)},
    ]
    turn = _complete(client, model, messages, force_answer=False)
    if turn is None or (cancelled is not None and cancelled()):
        return []
    raw = turn.get("prompts")
    found: list[str] = []
    for value in raw if isinstance(raw, list) else []:
        story = _STORY_LABEL.sub("", normalised(value)) if isinstance(value, str) else ""
        if story and len(story) <= MAX_IDEA_CHARS and story not in found:
            found.append(story)
        if len(found) == SUGGESTED_PROMPTS:
            break
    if not found:
        logger.warning("tribute stories for person %s: no usable story; reply=%s", person.id,
                       json.dumps(turn, ensure_ascii=False))
    return found


def tribute_people(conn: sqlite3.Connection, owner_id: int) -> set[int]:
    """The ids of the people who have at least one tribute."""
    return {
        int(row["person_id"]) for row in conn.execute(
            "SELECT json_extract(params, '$.person_id') AS person_id FROM groups"
            " WHERE owner_id = ? AND kind = 'memory'"
            " AND json_extract(params, '$.kind') = ?"
            " AND json_extract(params, '$.person_id') IS NOT NULL",
            (owner_id, TRIBUTE_KIND),
        )
    }


def tribute_candidates(conn: sqlite3.Connection, owner_id: int) -> list[PersonPhotos]:
    """Each person a tribute can be made for: a face in at least MIN_TRIBUTE_PHOTOS
    captioned photos, with the number of those photos, by name. A person may have several
    tributes (§11)."""
    rows = conn.execute(
        "SELECT pe.id AS id, pe.name AS name, COUNT(DISTINCT p.id) AS photos"
        " FROM people pe"
        " JOIN face_groups g ON g.person_id = pe.id AND g.owner_id = pe.owner_id"
        " JOIN faces f ON f.group_id = g.id"
        " JOIN photos p ON p.id = f.photo_id AND p.owner_id = pe.owner_id"
        " WHERE pe.owner_id = ? AND p.caption IS NOT NULL AND p.duplicate_of IS NULL"
        " GROUP BY pe.id, pe.name HAVING COUNT(DISTINCT p.id) >= ?",
        (owner_id, MIN_TRIBUTE_PHOTOS),
    ).fetchall()
    found = [PersonPhotos(id=row["id"], name=row["name"], photos=row["photos"])
             for row in rows]
    # Python, not COLLATE NOCASE: SQLite folds ASCII only, and names are often Cyrillic.
    return sorted(found, key=lambda person: (person.name.casefold(), person.id))


def compose_tribute(
    conn: sqlite3.Connection,
    client: InferenceClient,
    model: str,
    owner_id: int,
    person: Person,
    photo_ids: Sequence[int],
    *,
    signature: str,
    progress: Callable[[str, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    prompt: str = "",
) -> Memory | None:
    """Write the tribute about `person` from `photo_ids`, led by the owner's `prompt` (the
    story to tell) when there is one.

    `progress(stage, percent)` reports each step; `cancelled()` is checked between the
    model calls. None when the job was cancelled or no usable tribute came back."""
    candidates = list(photo_ids)
    story = normalised(prompt)
    if progress is not None:
        progress(WRITING, 20)
    # The FILM NAME, never the surname: friends at a party do not toast a surname (§11).
    hero = film_name(person.name, person.nickname)
    system = (_PROMPT_ME if person.relation is Relation.ME else _PROMPT).format(name=hero)
    lead = f"The hero: {hero}\n"
    if story:
        system += _STORY_RULE
        lead += f"The story to tell: {story}\n"
    messages: list[ChatMessage] = [
        {"role": "system", "content": system},
        {"role": "user", "content": lead + _summarise(conn, owner_id, candidates,
                                                      limit=MAX_TRIBUTE_PHOTOS)},
    ]
    turn = _complete(client, model, messages, force_answer=True)
    if cancelled is not None and cancelled():
        return None
    if turn is None:
        return None  # _complete logged why
    title = str(turn.get("title") or "").strip()
    description = str(turn.get("description") or "").strip()
    if turn.get("action") != "answer" or not turn.get("keep") or not title or not description:
        logger.warning("tribute for person %s: no usable answer; reply=%s", person.id,
                       json.dumps(turn, ensure_ascii=False))
        return None
    if hero.casefold() not in title.casefold():
        title = f"{hero}: {title}"
    dropped = set(turn.get("drop_photo_ids") or [])
    kept = [pid for pid in candidates if pid not in dropped]
    if len(kept) < MIN_TRIBUTE_PHOTOS:
        kept = candidates  # the model dropped nearly everything: keep, do not trust it
    if progress is not None:
        progress(TRANSLATING, 70)
    texts = {}
    for language in FILM_LANGUAGES:
        if language == DEFAULT_LANGUAGE:
            continue
        text = write_memory_text(client, model, title, description, language)
        if cancelled is not None and cancelled():
            return None
        if text is not None:
            texts[language] = text
    return Memory(title, description, _ordered(turn.get("order"), kept), signature,
                  kind=TRIBUTE_KIND, texts=texts, person_id=person.id,
                  person_name=person.name, prompt=story)
