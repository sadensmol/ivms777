import json
import logging
import sqlite3

from albums.memory_store import (
    Memory,
    MemoryText,
    memory_text,
    save_memory_text,
    stored_memory_text,
)
from albums.seeds import Candidate
from feed.language import DEFAULT as DEFAULT_LANGUAGE
from feed.language import LANGUAGES as FILM_LANGUAGES
from inference.client import ChatMessage, InferenceClient
from search.semantic import similar_photos

logger = logging.getLogger(__name__)

# Kept SHORT and ordered by what matters most. The long version of this prompt —
# every rule spelled out, ~450 tokens — read fine but a 2B model obeyed the first
# few lines and dropped the rest, so the voice rules at the bottom never landed.
# Fewer, blunter sentences with the voice FIRST is what actually changes the prose.
# Organize tells no story (§11): the description says only what holds the photos
# together. The story belongs to the film, which the person steers with its idea.
_SYSTEM_PROMPT = (
    "You are remembering ONE memory from someone's photos — an afternoon, a day, or "
    "a whole stay in one place (a week away is one memory, not seven). You get a "
    "Facts line (dates, weekday, part of day, town) and one line per photo: date · "
    "place · what is in it · tags.\n"
    "THE DESCRIPTION SAYS WHAT HOLDS THESE PHOTOS TOGETHER — 1-2 short, plain "
    "sentences: the occasion or the thread that joins them, where, and when. A cake "
    'with a number is a birthday and the number is the age ("her 4th birthday"); a '
    "lit tree with gifts is Christmas; painted faces at the end of October is "
    "Halloween. Name the town and the date or the span.\n"
    "TELL NO STORY: no feelings, no mood, no first person, no beginning or ending — "
    "the film tells the story later. No \"image\", \"photo\", \"picture\", "
    '"scene", "shows", "captures". Do not retell the photo lines one by one, and do '
    "not list things or colours.\n"
    "ONLY WHAT IS REALLY THERE. Mention a person only if a photo line mentions one "
    "— never add friends, family, guests or a crowd that is not in the lines. "
    "Invent no names and nothing that did not happen. A tag that fights the date "
    "loses. You may add "
    "ONE short well-known touch about a town that is named.\n"
    "Reply with ONLY one JSON object. For more context first: "
    '{"action":"expand","tool":"similar|facets|nearby","photo_id":<id>}.\n'
    "OTHERWISE ANSWER WITH ALL FIVE KEYS, none ever missing:\n"
    '{"action":"answer","keep":true,"title":"short, warm, names the town",'
    '"description":"the 1-2 plain sentences","drop_photo_ids":[],"order":[<photo ids>]}\n'
    "order is THE ORDER THIS MEMORY IS TOLD IN, and it is decided here and nowhere "
    "else: the album shows the photos in it, and every film made of this memory "
    "follows it. List every photo id you are keeping, exactly once. Put pictures of "
    "the same thing NEXT TO EACH OTHER — the same person, the same room, the same "
    "moment — so they read as one beat rather than scattered through the day. Then "
    "order those groups the way you would tell it: where it starts, what happened, "
    "how it ended. Chronological is a reasonable default, not a rule. Write the "
    "description FOR that order.\n"
    "drop_photo_ids holds only the odd photo that does not belong — plain numbers, "
    "usually none, NEVER all of them. Photos from the same town belong together "
    "even across several days unless they are truly unrelated; when in doubt, keep. "
    "If they are unrelated, reply exactly "
    '{"action":"answer","keep":false}.'
)

# The memory's title and description in a film language (§11, §13.2): the film page
# shows them in the film's language. Same voice as the agent's English.
_TEXT_PROMPT = (
    "Translate the title and the description of a memory from someone's photos into "
    "{language}. Keep every name, place, date and fact, in the same plain, factual "
    "words. Add nothing. Reply with ONLY one JSON object: "
    '{{"title": "...", "description": "..."}}'
)
_LANGUAGE_NAMES: dict[str, str] = {"ru": "Russian"}

# The prompt must fit the SMALLEST context we run: jetson's `llm_ctx: 2048` (§3.1,
# deliberately small to shrink gemma's resident footprint on the 8 GB board). At
# ~40 tokens per photo line, 24 lines plus the system prompt and the agent's own
# tool rounds leaves comfortable room; unbounded, a large cluster produced a 3326-
# token request that llama-server rejected outright. Captions are the long part of
# a line, so they are clipped too — a caption is one sentence in practice, and the
# cap only bites on pathological ones.
MAX_SUMMARY_PHOTOS = 24
MAX_CAPTION_CHARS = 160

# Tag dimensions that describe the PICTURE, not the day. Fed "sharp, top-down,
# pastel" the model wrote them into the story ("a moment filled with sharp, joyful
# holiday cheer"), and they crowd out the four tag slots that carry meaning. The
# agent gets subject/setting/occasion/season/emotion/vibe/light only.
SKIPPED_TAG_DIMENSIONS = ("composition", "palette", "quality")


def compose_memory(
    conn: sqlite3.Connection,
    client: InferenceClient,
    model: str,
    owner_id: int,
    candidate: Candidate,
    *,
    signature: str,
    max_rounds: int = 3,
    use_captions: bool = True,
) -> Memory | None:
    """Curate + narrate one candidate via a bounded agent loop (§11, §9.1).

    Returns a Memory when the agent keeps the candidate, or None when it skips
    it, drops it below two photos, or emits output we cannot use.
    """
    facts = _cluster_facts(conn, owner_id, candidate.photo_ids)
    messages: list[ChatMessage] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": facts + _summarise(conn, owner_id, candidate.photo_ids)},
    ]
    for round_no in range(max_rounds + 1):
        force_answer = round_no == max_rounds
        turn = _complete(client, model, messages, force_answer)
        if turn is None:
            return None  # _complete logged why
        if turn.get("action") == "expand" and not force_answer:
            messages.append({"role": "assistant", "content": json.dumps(turn)})
            messages.append(
                {"role": "user", "content": _run_tool(conn, owner_id, turn, use_captions)}
            )
            continue
        if turn.get("action") != "answer" or not turn.get("keep"):
            _skip(candidate, "keep=false or no answer", turn)
            return None
        dropped = set(turn.get("drop_photo_ids") or [])
        kept = [pid for pid in candidate.photo_ids if pid not in dropped]
        if len(kept) < 2:
            # keep=true but nothing left to keep: the model contradicted itself (it
            # has listed EVERY id as dropped). Repaired, not trusted — the keep wins.
            if dropped:
                logger.warning("memory candidate %s: drop_photo_ids %s would leave %d "
                               "photo(s); ignoring the drops", candidate.photo_ids,
                               sorted(dropped), len(kept))
            kept = list(candidate.photo_ids)
        title = (turn.get("title") or "").strip()
        description = (turn.get("description") or "").strip()
        if len(kept) < 2 or not title or not description:
            missing = [name for name, ok in (("2+ photos", len(kept) >= 2),
                                             ("title", title), ("description", description))
                       if not ok]
            _skip(candidate, f"answer lacks {', '.join(missing)}", turn)
            return None
        texts = {
            language: text for language in FILM_LANGUAGES if language != DEFAULT_LANGUAGE
            if (text := write_memory_text(client, model, title, description, language))
        }
        return Memory(title, description, _ordered(turn.get("order"), kept), signature,
                      texts=texts)
    return None


def ensure_memory_text(
    conn: sqlite3.Connection, client: InferenceClient, model: str, group_id: int,
    language: str,
) -> MemoryText:
    """The memory's title and description in `language`, written by one model call and
    stored with the memory when it has none in that language yet (§11).

    English, or a stored text, costs no call. A failed call returns the English text and
    stores nothing, so the next film in `language` tries again. Raises LookupError when
    `group_id` is not a memory."""
    english = memory_text(conn, group_id, DEFAULT_LANGUAGE)
    if language == DEFAULT_LANGUAGE:
        return english
    stored = stored_memory_text(conn, group_id, language)
    if stored is not None:
        return stored
    written = write_memory_text(client, model, english.title, english.description, language)
    if written is None:
        return english
    if not save_memory_text(conn, group_id, language, written, written_from=english):
        logger.info("memory %r: retold while its %s title and description were written; "
                    "they are not kept", english.title, language)
        return memory_text(conn, group_id, language)
    logger.info("memory %r: %s title and description written", english.title, language)
    return written


def write_memory_text(
    client: InferenceClient, model: str, title: str, description: str, language: str,
) -> MemoryText | None:
    """The memory's title and description written in `language` by one model call, or
    None when the call fails or its answer lacks either text.

    A translation of the finished English text rather than a second agent run: the agent
    prompt is kept short because a small model drops its later rules. A failure is
    logged here, naming the memory, and costs only the translation (§11)."""
    messages: list[ChatMessage] = [
        {"role": "system", "content": _TEXT_PROMPT.format(language=_LANGUAGE_NAMES[language])},
        {"role": "user", "content": json.dumps({"title": title, "description": description},
                                               ensure_ascii=False)},
    ]
    try:
        raw = client.complete(model, messages, timeout=60.0)
    except Exception:  # a failed translation must never cost the memory
        logger.warning("memory %r: the %s title and description call failed; it stays "
                       "English", title, language, exc_info=True)
        return None
    try:
        reply = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except ValueError:
        reply = None
    written = reply if isinstance(reply, dict) else {}
    new_title, new_description = written.get("title"), written.get("description")
    if (not isinstance(new_title, str) or not new_title.strip()
            or not isinstance(new_description, str) or not new_description.strip()):
        logger.warning("memory %r: no usable %s title and description in %r; it stays "
                       "English", title, language, raw)
        return None
    return MemoryText(title=new_title.strip(), description=new_description.strip())


def _skip(candidate: Candidate, reason: str, turn: dict) -> None:
    """Say why a candidate was dropped, with the model's reply. A rebuild that keeps
    nothing is otherwise indistinguishable from one that never ran."""
    logger.warning("memory candidate %s skipped: %s; reply=%s",
                   candidate.photo_ids, reason, json.dumps(turn, ensure_ascii=False))


def _ordered(raw, kept: list[int]) -> list[int]:
    """The photo ids in the order the memory is TOLD in.

    This is decided once, here, and then never again: the album shows the photos in
    this order and every film of this memory follows it, until the memory itself is
    rebuilt (design §11, §11.1). A story pass free to re-sequence per film gave the
    same memory a different shape on every regeneration.

    Repaired rather than trusted — ids that were dropped or invented are ignored, and
    anything the agent forgot is appended in its original order, so the memory can
    never silently lose a photograph it decided to keep.
    """
    allowed = set(kept)
    seen: set[int] = set()
    order: list[int] = []
    for value in raw if isinstance(raw, list) else []:
        try:
            pid = int(value)
        except (TypeError, ValueError):
            continue
        if pid in allowed and pid not in seen:
            seen.add(pid)
            order.append(pid)
    order.extend(pid for pid in kept if pid not in seen)
    return order


def _summarise(
    conn: sqlite3.Connection, owner_id: int, photo_ids: list[int], *, limit: int = MAX_SUMMARY_PHOTOS
) -> str:
    """One compact line per photo: id, date, place, caption, top tags (~40 tokens).

    **Capped at `limit` lines.** A seed candidate is every photo in a time/place
    cluster and has no upper bound — a busy day can hold a hundred. At ~40 tokens
    each that overruns the jetson's 2048-token context and `llama-server` rejects
    the whole request ("request (3326 tokens) exceeds the available context size"),
    which used to abort the entire rebuild. The agent only needs enough of the
    cluster to judge whether it is one coherent memory, so the summary is truncated
    and says so — the omitted photos are still kept in the memory, they just do not
    each get a line in the prompt.
    """
    lines: list[str] = []
    omitted = max(0, len(photo_ids) - limit)
    shown = photo_ids[:limit]
    places = _place_names(conn, shown)
    for photo_id in shown:
        photo = conn.execute(
            "SELECT shot_at, caption FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, owner_id),
        ).fetchone()
        if photo is None:
            continue
        place = places.get(photo_id, "place unknown")
        tags = ", ".join(
            r["label"] for r in conn.execute(
                "SELECT t.label FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id"
                f" WHERE pt.photo_id = ? AND t.dimension NOT IN ({_marks(list(SKIPPED_TAG_DIMENSIONS))})"
                " ORDER BY pt.score DESC LIMIT 4",
                (photo_id, *SKIPPED_TAG_DIMENSIONS),
            )
        )
        caption = (photo["caption"] or "")[:MAX_CAPTION_CHARS]
        lines.append(
            f"[{photo_id}] {photo['shot_at'] or 'no date'} · {place} · "
            f"{caption}" + (f" · tags: {tags}" if tags else "")
        )
    summary = "Photos:\n" + "\n".join(lines)
    if omitted:
        # Say it outright: the agent must not read the truncation as "the cluster
        # is only this big" and judge coherence on a partial view.
        summary += f"\n(+{omitted} more photos in this cluster, not listed)"
    return summary


def _cluster_facts(conn: sqlite3.Connection, owner_id: int, photo_ids: list[int]) -> str:
    """The 'When / Where / Camera' spine of the whole cluster, from EXIF (§6.2).

    The per-photo lines say what is IN each frame; this says what the day WAS —
    the date(s), the weekday and the part of day, the town, the camera. It is read
    from the EXIF facets the ingest stage already derives, which the agent
    otherwise never sees, and it is what turns "photos of a street" into "a Sunday
    afternoon in Tbilisi". One line per cluster, so it costs ~30 tokens.
    """
    dates = sorted(
        {
            row["shot_at"][:10]
            for row in conn.execute(
                f"SELECT shot_at FROM photos WHERE owner_id = ?"
                f" AND id IN ({_marks(photo_ids)}) AND shot_at IS NOT NULL",
                (owner_id, *photo_ids),
            )
        }
    )
    facets = _facet_values(conn, photo_ids, ("weekday", "time_of_day", "camera_model"))
    parts = []
    if dates:
        when = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
        if len(dates) == 1:
            # A single day earns its weekday and its part of the day; a multi-day
            # cluster does not — "Friday, afternoon" would be a lie about the rest.
            when += "".join(
                f", {facets[key][0]}" for key in ("weekday", "time_of_day") if facets.get(key)
            )
        parts.append(f"When: {when}")
    places = sorted(set(_place_names(conn, photo_ids).values()))
    if places:
        parts.append(f"Where: {'; '.join(places[:3])}")
    if facets.get("camera_model"):
        parts.append(f"Camera: {'; '.join(facets['camera_model'][:2])}")
    return ("Facts — " + " · ".join(parts) + "\n") if parts else ""


def _marks(values: list[int]) -> str:
    return ",".join("?" * len(values))


def _facet_values(
    conn: sqlite3.Connection, photo_ids: list[int], keys: tuple[str, ...]
) -> dict[str, list[str]]:
    """key -> its distinct values across the cluster, most common first."""
    if not photo_ids:
        return {}
    rows = conn.execute(
        f"SELECT key, value_text, count(*) AS n FROM photo_facets"
        f" WHERE photo_id IN ({_marks(photo_ids)})"
        f" AND key IN ({','.join('?' * len(keys))}) AND value_text IS NOT NULL"
        " AND value_text != '' GROUP BY key, value_text ORDER BY n DESC",
        (*photo_ids, *keys),
    )
    values: dict[str, list[str]] = {}
    for row in rows:
        values.setdefault(row["key"], []).append(row["value_text"])
    return values


def _place_names(conn: sqlite3.Connection, photo_ids: list[int]) -> dict[int, str]:
    """photo_id -> "Borjomi, Georgia" from the reverse-geocoded facets (§6.2, §11).

    **The agent is never given raw coordinates.** The facets stage already resolves
    every GPS point to a real place offline, and a small model cannot: fed
    `41.68,44.86` it wrote titles like "Activities in a location on December 1" and
    descriptions ending "at coordinates 42.17, 42.93". Design §11 is explicit that a
    place is a name a person recognises and bare lat/long belongs on `/photo` only,
    so a photo whose place cannot be named is simply "place unknown" here.
    """
    if not photo_ids:
        return {}
    marks = ",".join("?" * len(photo_ids))
    rows = conn.execute(
        "SELECT photo_id, key, value_text FROM photo_facets"
        f" WHERE photo_id IN ({marks}) AND key IN ('place_city', 'place_country')",
        tuple(photo_ids),
    )
    parts: dict[int, dict[str, str]] = {}
    for row in rows:
        if row["value_text"]:
            parts.setdefault(row["photo_id"], {})[row["key"]] = row["value_text"]
    names: dict[int, str] = {}
    for photo_id, place in parts.items():
        ordered = [place[key] for key in ("place_city", "place_country") if key in place]
        names[photo_id] = ", ".join(ordered)
    return names


def _run_tool(
    conn: sqlite3.Connection, owner_id: int, turn: dict, use_captions: bool = True
) -> str:
    """Run one read-only expansion tool; always returns a short text block."""
    tool = turn.get("tool")
    photo_id = turn.get("photo_id")
    if tool == "similar" and isinstance(photo_id, int):
        ids = [
            r["id"]
            for r in similar_photos(conn, owner_id, photo_id, k=5, use_captions=use_captions)
        ]
        return "Similar photos: " + (_summarise(conn, owner_id, ids) if ids else "(none)")
    if tool == "facets" and isinstance(photo_id, int):
        facts = [
            f"{r['key']}={r['value_text'] if r['value_text'] is not None else r['value_num']}"
            for r in conn.execute(
                "SELECT key, value_text, value_num FROM photo_facets WHERE photo_id = ?",
                (photo_id,),
            )
        ]
        return f"Facets for [{photo_id}]: " + (", ".join(facts) or "(none)")
    if tool == "nearby" and isinstance(photo_id, int):
        near = [
            r["id"] for r in conn.execute(
                "SELECT p2.id FROM photos p1 JOIN photos p2 ON p2.owner_id = p1.owner_id"
                " WHERE p1.id = ? AND p2.id != p1.id AND p2.shot_at IS NOT NULL"
                " AND p2.media_type = 'image'"
                " AND abs(julianday(p2.shot_at) - julianday(p1.shot_at)) < 0.25"
                " ORDER BY p2.shot_at LIMIT 5",
                (photo_id,),
            )
        ]
        return "Nearby in time: " + (_summarise(conn, owner_id, near) if near else "(none)")
    return "(no result)"


def _complete(
    client: InferenceClient, model: str, messages: list[ChatMessage], force_answer: bool
) -> dict | None:
    """One model turn -> parsed JSON dict, or None if the output is unusable.

    No strict json_schema (Ollama's strict mode is unreliable with the mixed
    expand/answer shape); the reply is expected to be a bare JSON object and
    parsed leniently. Anything unparseable skips the candidate (§11).

    A FAILED CALL SKIPS THIS CANDIDATE — it never aborts the build. The catch used
    to list only the parse errors, so an `httpx.HTTPStatusError` (a 500 from
    `/text/complete`, e.g. a prompt over the context limit) propagated out through
    `build_memories` and killed the background thread: one bad cluster and the
    whole rebuild died with nothing stored. The failure is logged rather than
    swallowed silently, because a rebuild that quietly keeps zero memories is
    indistinguishable from a library with no memories in it.
    """
    turn_messages = messages
    if force_answer:
        turn_messages = [
            *messages,
            {"role": "user", "content": "Answer now with a keep/skip decision (action=answer)."},
        ]
    try:
        raw = client.complete(model, turn_messages, timeout=60.0)
    except Exception:  # one candidate must never abort the build
        logger.exception("memory composition call failed; skipping this candidate")
        return None
    try:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            parsed = None
        else:
            parsed = json.loads(raw[start : end + 1])
    except (json.JSONDecodeError, ValueError, KeyError):
        parsed = None
    if not isinstance(parsed, dict):
        logger.warning("memory composition reply unparseable; skipping: %r", raw)
        return None
    return parsed
