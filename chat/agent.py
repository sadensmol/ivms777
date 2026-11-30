import json
import re
import sqlite3

from chat.context import build_context
from chat.retrieve import retrieve as fusion_retrieve
from embedding.base import Embedder
from embedding.caption_text import embed_caption_texts
from embedding.vectors import l2_normalize
from inference.client import InferenceClient
from search.keyword import keyword_search
from search.people import NamedPeople, only_filler, people_in_text, photos_of_people
from search.planner import plan, spec_to_params
from search.rerank import rerank
from search.retriever import Query, _hard_filter, candidates
from search.semantic import search_photos, search_photos_scored, similar_photos

# The agent only handles the SEMANTIC tail — open-ended photo search. Counts,
# memories, and periods are answered deterministically by `direct_answer` BEFORE
# the lease (§10), so the loop needs no fact/memory tools; its whole job is to pull
# and verify candidate photos. Tool-calls are schema-constrained (see
# `_TOOL_CALL_SCHEMA`), so the model can only emit a valid action naming a real
# tool — the "malformed JSON / made-up tool" failure mode is gone.
_AGENT_SYSTEM = (
    "You find the photos in a personal library that answer the user's question. "
    "You are given candidate photos (id, date, caption, tags). Return ONLY the ids "
    "whose caption/tags actually match the question — verify each one; never invent "
    "a match. Reply with ONLY a JSON object.\n"
    "To pull more candidates, expand with a tool:\n"
    '- {"action":"expand","tool":"search","query":"..."} — more photos matching a phrase.\n'
    '- {"action":"expand","tool":"similar","photo_id":<id>} — photos that look like that one.\n'
    '- {"action":"expand","tool":"nearby","photo_id":<id>} — photos taken around the same time.\n'
    'When ready, answer with {"action":"answer","photo_ids":[...]} — the ids you verified, '
    "or an empty list if none match.\n"
    "Never state a count or total you did not actually count; speak only about the "
    "photos shown to you.\n"
    "Examples:\n"
    'Q: dogs on a beach → {"action":"expand","tool":"search","query":"dog on a beach"}\n'
    'then → {"action":"answer","photo_ids":[12,40]}\n'
    'Q: nothing fits → {"action":"answer","photo_ids":[]}'
)

# Strict tool-call shape (OpenAI structured-output compatible: every key required,
# optionals made nullable). The keystone of the hybrid — the weak planner cannot
# emit invalid JSON or a tool that does not exist.
_TOOL_CALL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": ["expand", "answer"]},
        "tool": {"type": ["string", "null"], "enum": ["search", "similar", "nearby", None]},
        "query": {"type": ["string", "null"]},
        "photo_id": {"type": ["integer", "null"]},
        "photo_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["action", "tool", "query", "photo_id", "photo_ids"],
}

# --- Agentic tool router (plan 17) --------------------------------------------
# Every routing/tool-selection call emits ONE small JSON object, so it is capped here.
# Without a cap a grammar-constrained decode that never closes the object runs to the
# whole KV context (2048 on jetson, §3.1) and returns an EMPTY string — measured: 1606
# tokens, `truncated = 1`, 56 s, no output, the loop silently degrading to "no tool".
_ROUTING_MAX_TOKENS = 128
# Chat is a GENERAL assistant that is ALSO agentic over the user's library. It is
# NOT limited to photo questions: general knowledge / chit-chat is answered directly.
# One schema-constrained routing decision picks a tool ONLY when the question is
# about the user's own photos or memories — otherwise `none` (answer from the model's
# own knowledge). The photo tool is SigLIP **image↔text** (`search_library`), which is
# what SigLIP is for; captions/`caption_vec` are not used here (plan 17, §10).
_ROUTER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "tool": {"type": "string", "enum": ["search_library", "search_memories", "none"]},
        "query": {"type": ["string", "null"]},
    },
    "required": ["tool", "query"],
}
_ROUTER_SYSTEM = (
    "You route a chat message for a personal photo app. Pick the ONE tool needed to "
    "answer it, using the user's OWN photos/memories only when the message is about "
    "them:\n"
    "- search_library: the user wants their photos OF something (a person, animal, "
    "object, place, scene, activity). Set query to the visual thing to find, e.g. "
    "'a man in black', 'dogs', 'the beach at sunset'.\n"
    "- search_memories: the user asks about one of their saved memories/trips/albums "
    "by name or theme. Set query to that name or theme.\n"
    "- none: ANYTHING ELSE — general knowledge, facts, advice, chit-chat, or any "
    "question not about the user's own photos/memories. The assistant answers these "
    "itself; DO NOT force a photo search.\n"
    "Reply with ONLY the JSON object."
)


def route(client: InferenceClient, model: str, question: str) -> dict:
    """One agentic routing decision (plan 17): which tool, if any, this question needs.
    Returns {"tool": "search_library"|"search_memories"|"none", "query": str|None}.
    Any failure routes to `none` so chat still answers (as a general assistant)."""
    messages = [
        {"role": "system", "content": _ROUTER_SYSTEM},
        {"role": "user", "content": question},
    ]
    try:
        raw = client.complete(
            model, messages, json_schema=_ROUTER_SCHEMA, timeout=20.0, temperature=0,
            max_tokens=_ROUTING_MAX_TOKENS,
        )
    except Exception:  # noqa: BLE001 — backend without structured output → plain call
        try:
            raw = client.complete(
                model, messages, timeout=20.0, temperature=0,
                max_tokens=_ROUTING_MAX_TOKENS,
            )
        except Exception:  # noqa: BLE001 — router is best-effort; default to a plain answer
            return {"tool": "none", "query": None}
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return {"tool": "none", "query": None}
    try:
        parsed = json.loads(raw[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return {"tool": "none", "query": None}
    tool = parsed.get("tool")
    if tool not in ("search_library", "search_memories"):
        tool = "none"
    return {"tool": tool, "query": (parsed.get("query") or "").strip() or None}


def search_library(
    conn: sqlite3.Connection, embedder: Embedder, owner_id: int, query: str, *, k: int = 12
) -> list[int]:
    """The photo-finder tool: SigLIP **image↔text** retrieval (query text vs each
    photo's image embedding) — `search_photos`, best first. No captions (plan 17).

    A query that names the owner's people searches only their photos (§10 *Chat by
    person*): the SigLIP hits for the rest of the query first, cut by the core's hard
    filter, then their newest photos. A name never reaches SigLIP, and names with only
    photo words left never wake it."""
    named = people_in_text(conn, owner_id, query)
    if not named.person_ids:
        return search_photos(conn, embedder, owner_id, query, k=k)
    pool = photos_of_people(conn, owner_id, named.person_ids)
    if not pool:
        return []
    first: list[int] = []
    if not only_filler(named.rest):
        hits = search_photos(conn, embedder, owner_id, named.rest, k=200)
        person = ",".join(str(person_id) for person_id in named.person_ids)
        first = _hard_filter(conn, owner_id, {"person": person}, hits)
    shown = set(first)
    return [*first, *(pid for pid in pool if pid not in shown)][:k]


def _only_people(conn: sqlite3.Connection, owner_id: int, text: str) -> NamedPeople | None:
    """The people `text` names when it names nothing else, or None."""
    named = people_in_text(conn, owner_id, text)
    return named if named.person_ids and only_filler(named.rest) else None


def search_memories(conn: sqlite3.Connection, owner_id: int, query: str) -> list[dict]:
    """The memory-finder tool: memories whose name/theme matches `query` (or all of
    them for a plural/all request), as {name, date, size} (reuses `memories_for_show`)."""
    return memories_for_show(conn, owner_id, query)


def retrieve(
    conn: sqlite3.Connection,
    embedder: Embedder,
    client: InferenceClient,
    *,
    owner_id: int,
    question: str,
    dimensions: list[str],
    caption_embed_model: str,
    tag_score_min: float,
    planner_model: str,
    k: int = 8,
) -> list[int]:
    """Chat candidate retrieval (§10): plan -> core candidates -> hard-filter ->
    rank the caption vectors by meaning -> **top-k** (NO floor).

    The planner splits the question into HARD facet/date filters and SOFT tag hints,
    then candidate generation runs through the retriever core (`search/retriever.py`),
    so chat does not roll its own fusion. Those candidates are then ranked by
    caption-meaning cosine against the query — both embedded by the dedicated text
    embedder (`caption_embed_model`, `nomic-embed-text`, design §4) — and the top-k are
    returned as the SEED for the agent's verify loop. There is deliberately **no
    cosine floor**: nomic's baseline is high, so a fixed floor is meaningless (design
    §4); honest-empty is the AGENT's job (`agent_retrieve`), which reads the shortlisted
    captions and answers `[]` when none match. `tag_score_min` is accepted for
    signature parity (planner tags are soft, never a gate).

    Returns up to k caption-nearest candidates. Any failure degrades to today's
    fusion retrieval so chat never breaks."""
    if not question.strip():
        return []
    try:
        spec = plan(client, planner_model, question, dimensions)
        hard_filters = spec_to_params(spec, query=question, dimensions=dimensions)
        query = Query(
            text=spec.semantic or question, hard_filters=hard_filters,
            soft_tags=spec.tags, k=200,
        )
        ids = candidates(conn, embedder, owner_id, query)
        ids = _hard_filter(conn, owner_id, query.hard_filters, ids)
        if not ids:
            return []
        # Embed the query with the SAME dedicated text embedder that wrote caption_vec
        # (design §4, §9) so the cosine is in one space, then take the top-k nearest.
        query_vec = l2_normalize(
            embed_caption_texts(client, caption_embed_model, [question], is_query=True)[0]
        )
        return [pid for pid, _ in rerank(conn, query_vec, ids)][:k]
    except Exception:  # noqa: BLE001 — degrade to fusion, never crash the chat route
        return fusion_retrieve(conn, embedder, owner_id, question, k=k)


def agent_retrieve(
    conn: sqlite3.Connection,
    embedder: Embedder,
    client: InferenceClient,
    *,
    owner_id: int,
    question: str,
    dimensions: list[str],
    caption_embed_model: str,
    tag_score_min: float,
    planner_model: str,
    k: int = 8,
    max_rounds: int = 3,
) -> list[int]:
    """Bounded verify/refine loop over the retriever's candidates for the SEMANTIC
    tail of chat (§10, §9.1 exception). Counts, memories, and periods are answered
    by `direct_answer` before the lease, so this loop only ever sees open-ended
    photo questions: it pulls candidates (`search`/`similar`/`nearby`), verifies
    them, and returns the ids the model stood behind (<= k), or [] when none match.
    Any loop failure degrades to the seed candidates."""
    seed = retrieve(
        conn, embedder, client, owner_id=owner_id, question=question,
        dimensions=dimensions, caption_embed_model=caption_embed_model,
        tag_score_min=tag_score_min, planner_model=planner_model, k=max(k, 30),
    )
    if not seed:
        return []
    known = set(seed)
    messages = [
        {"role": "system", "content": _AGENT_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n{_summarise(conn, owner_id, seed)}"},
    ]
    try:
        for round_no in range(max_rounds + 1):
            force = round_no == max_rounds
            turn = _turn(client, planner_model, messages, force)
            if turn is None:
                return seed[:k]
            if turn.get("action") == "expand" and not force:
                extra = _tool(conn, embedder, owner_id, turn)
                known.update(extra)
                messages.append({"role": "assistant", "content": json.dumps(turn)})
                messages.append({"role": "user", "content": _summarise(conn, owner_id, extra)})
                continue
            verified = [pid for pid in (turn.get("photo_ids") or []) if pid in known]
            return verified[:k]
    except Exception:  # noqa: BLE001 — degrade to the seed candidates
        return seed[:k]
    return seed[:k]


def _summarise(conn: sqlite3.Connection, owner_id: int, photo_ids: list[int]) -> str:
    lines: list[str] = []
    for pid in photo_ids:
        row = conn.execute(
            "SELECT shot_at, caption FROM photos WHERE id = ? AND owner_id = ?",
            (pid, owner_id),
        ).fetchone()
        if row is None:
            continue
        tags = ", ".join(
            r["label"] for r in conn.execute(
                "SELECT t.label FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id"
                " WHERE pt.photo_id = ? ORDER BY pt.score DESC LIMIT 4", (pid,))
        )
        lines.append(
            f"[{pid}] {row['shot_at'] or 'no date'} · {row['caption'] or ''}"
            + (f" · tags: {tags}" if tags else "")
        )
    return "Candidates:\n" + "\n".join(lines) if lines else "Candidates: (none)"


def _tool(
    conn: sqlite3.Connection, embedder: Embedder, owner_id: int, turn: dict
) -> list[int]:
    """Run one read-only candidate tool; returns more candidate photo ids — never
    raises. `search`/`similar`/`nearby` are the only tools: the agent's job is to
    widen the candidate pool, not to compute facts (those are `direct_answer`'s)."""
    tool, query, photo_id = turn.get("tool"), turn.get("query"), turn.get("photo_id")
    if tool == "search" and isinstance(query, str):
        return search_photos(conn, embedder, owner_id, query, k=10)
    if tool == "similar" and isinstance(photo_id, int):
        return [r["id"] for r in similar_photos(conn, owner_id, photo_id, k=5)]
    if tool == "nearby" and isinstance(photo_id, int):
        return [
            r["id"] for r in conn.execute(
                "SELECT p2.id FROM photos p1 JOIN photos p2 ON p2.owner_id = p1.owner_id"
                " WHERE p1.id = ? AND p2.id != p1.id AND p2.shot_at IS NOT NULL"
                " AND abs(julianday(p2.shot_at) - julianday(p1.shot_at)) < 0.25"
                " ORDER BY p2.shot_at LIMIT 5", (photo_id,))
        ]
    return []


# --- Aggregate tools: real numbers, never inferred from the shown candidates ---

_COUNT_INTENT = re.compile(
    r"\b(how many|how much|number of|count of|total number|total of"
    # "total <photoword>" ("what total photos do I have") — a total-count phrasing
    # with no "how many"/"number of". Kept photo-word-scoped so "a total eclipse"
    # is never mistaken for a count.
    r"|total\s+(?:photos?|images?|pictures?|pics?|photographs?|shots?))\b",
    re.IGNORECASE,
)
# The thing being counted, when the question narrows it: "...with dogs", "...of the dog".
_COUNT_SUBJECT = re.compile(
    r"\b(?:with|of|containing|showing|that (?:have|contain|show)|tagged)\s+(.+?)[?.!]*\s*$", re.IGNORECASE
)
# Words in a bare "how many photos …" total question that are NOT a narrowing subject.
_PHOTO_WORD = re.compile(r"\b(?:photos?|images?|pictures?|pics?|photographs?|shots?)\b", re.IGNORECASE)
_TOTAL_FILLER = re.compile(
    r"\b(?:what|whats|which|do|does|did|i|we|you|my|our|us|the|a|an|there|are|is|be|been|"
    r"have|has|had|got|hold|holding|currently|now|right|stored|saved|in|of|total|"
    r"altogether|all|together)\b",
    re.IGNORECASE,
)


def _plain_total(question: str) -> bool:
    """True when a "how many …" question is the plain whole-library total —
    answerable straight from the DB. False when it narrows to a referent the DB
    cannot count deterministically ("how many similar to this dog" needs embedding
    similarity, not a keyword count): those decline here and reach the model path
    (§10), so chat never confabulates the library total for a relational count.

    Removes the count phrase, photo words, and generic filler; if only library
    words (incl. the common "libray" typo class) or nothing remain, it is the whole
    library — any other leftover word means it narrows to something else."""
    rest = _TOTAL_FILLER.sub(" ", _PHOTO_WORD.sub(" ", _COUNT_INTENT.sub(" ", question)))
    leftovers = (token.strip("?.!,'\"“”") for token in rest.split())
    return all(not token or token.lower().startswith("libr") for token in leftovers)


# "find/show me photos of X" — a request to SEE photos, matched deterministically.
_SHOW_INTENT = re.compile(
    r"\b(show|find|see|display|give|get|list|search)\b", re.IGNORECASE
)


def is_photo_show(question: str) -> bool:
    """True for "find/show me photos of X" — the user wants to SEE photos (§10).

    Two jobs. It establishes, with NO model call, that the question is about the
    library, which is what licenses waking SigLIP up front (the rule is never to
    load it on a guess — see `agentic_gather`). And it is the phrasing the weak
    router gets wrong: asked "find me all photos with dog", gemma4-E2B called
    `count_photos` instead of `search`, so the loop gathered only
    `count: 1 photo(s) matching "dog"` — no photo blocks — and then invented both a
    photo id and a caption to answer with. Retrieving first means the answer has
    real photos to cite.

    A count ("how many photos with dogs") and a memory request are NOT this: they
    have their own deterministic matchers and must keep them.
    """
    return (
        bool(_SHOW_INTENT.search(question))
        and bool(_PHOTO_WORD.search(question))
        and not is_aggregate_question(question)
        and not is_memory_show(question)
    )


def is_aggregate_question(question: str) -> bool:
    """True when the question is a count/aggregate ("how many …", "number of …").
    Chat answers these from the deterministic facts alone, never by counting the
    handful of photos it happened to retrieve (§10, the "8 photos" bug)."""
    return bool(_COUNT_INTENT.search(question))


# App-specific vocabulary — a question naming any of these is ABOUT the library or an
# app feature, so it is NEVER off-topic and Guardrails must never refuse it (§10),
# whatever the weak router decides. Counts and memory-intent are caught by their own
# matchers below; this covers the rest (albums, uploads, organize, tags, cameras, the
# library itself).
_APP_TOPIC = re.compile(
    r"\b(photos?|pictures?|images?|pics?|photographs?|shots?|librar(?:y|ies)|"
    r"memor(?:y|ies)|albums?|collections?|organi[sz]e[ds]?|uploads?|folders?|"
    r"tags?|tagged|captions?|faces?|cameras?|lens|lenses|galler(?:y|ies))\b",
    re.IGNORECASE,
)


def is_app_topic(question: str) -> bool:
    """True when the question is about the photo library or an app feature — a count,
    a memory, an album, an upload, tags, cameras, the library itself (§10). Guardrails
    must NEVER refuse these as off-topic, regardless of what the weak router decides —
    a deterministic override so app functionality is never turned away."""
    return (
        is_aggregate_question(question)
        or bool(_MEMORY_INTENT.search(question))
        or bool(_APP_TOPIC.search(question))
    )


# The counted noun right after "how many" / "number of" — the reliable signal for
# WHICH thing is being counted (photos vs memories vs months/years). Reading it
# fixes "how many photos are in my Borjomi memory" (counted noun = photos, not a
# memory count) and "how many photos this year" (photos, not a periods span).
_COUNTED = re.compile(r"\b(?:how many|number of|count of)\s+([a-z]+)", re.IGNORECASE)


def _count_subject(question: str) -> str:
    """The clean subject of a subject-count ("...with dogs" -> "dogs", "number of
    beach photos" -> "beach"), or "" when there is none. Photo words and leading
    determiners are stripped so the residue is a real FTS term, never the word
    "photos" itself.

    `_COUNT_SUBJECT` anchors on the FIRST preposition, so "number OF photos with
    dog" captures "photos with dog"; once "photos" is gone a stray leading "with"
    (and its determiner) remains — that leaked "with dog" is what made the keyword
    count 0. So strip a leading RUN of prepositions/determiners, not just one."""
    match = _COUNT_SUBJECT.search(question)
    if not match:
        return ""
    subject = _PHOTO_WORD.sub(" ", match.group(1))
    subject = re.sub(
        r"^\s*(?:(?:with|of|containing|showing|tagged|my|the|a|an|any|some)\s+)+",
        "", subject, flags=re.IGNORECASE,
    )
    return " ".join(subject.split()).strip(" ?.!,'\"“”")


def _memory_show_answer(conn: sqlite3.Connection, owner_id: int, question: str) -> str:
    """The no-model text for a "show/find a memory" question — the memory itself is
    rendered as a card by the web layer (re-derived from the same question). A
    plural/all request names the count; a single hit names the memory; a miss is
    an honest "couldn't find it", never a trip to the planner."""
    memories = memories_for_show(conn, owner_id, question)
    if not memories:
        terms = _memory_terms(question)
        return (f'I could not find a memory matching "{terms}".' if terms
                else "You do not have any memories yet.")
    if len(memories) == 1:
        m = memories[0]
        return f'Here is your "{m["name"]}" memory — {m["size"]} photo(s).'
    return f"Here are your {len(memories)} memories."


def direct_answer(conn: sqlite3.Connection, owner_id: int, question: str) -> str | None:
    """Answer any DB-answerable question straight from SQLite — NO model, NO CHAT
    lease (§8.1, §10) — so the weak planner never sees it. Returns None to DECLINE
    (semantic / relational / ambiguous), so the question falls through to the agent
    loop. Every matcher is conservative: it fires only when confident and NEVER
    returns a confidently-wrong answer — a decline is always safe, a wrong answer is
    the bug that "all" was. See the routing matrix in tests/test_chat_routing.py."""
    # Memory show/list — deterministic from the question, not a count.
    if is_memory_show(question):
        return _memory_show_answer(conn, owner_id, question)
    q = question.lower()
    if not _COUNT_INTENT.search(q):
        return None
    counted = _COUNTED.search(q)
    noun = counted.group(1) if counted else ""
    if noun.startswith("memor"):
        n = len(list_memories(conn, owner_id))
        return f"You have {n} " + ("memory" if n == 1 else "memories") + " in your library."
    if noun in ("month", "months", "year", "years"):
        grain = "year" if noun.startswith("year") else "month"
        n, _ = count_periods(conn, owner_id, grain)
        return f"Your photos span {n} {grain if n == 1 else grain + 's'}."
    subject = _count_subject(question)
    named = _only_people(conn, owner_id, subject) if subject else None
    if named is not None:
        n = len(photos_of_people(conn, owner_id, named.person_ids))
        return f"You have {n} photo(s) of {' and '.join(named.names)}."
    if subject and not re.search(r"\b(photo|image|picture|librar|total|memor)\b", subject, re.IGNORECASE):
        n = count_photos(conn, owner_id, subject)
        return f"You have {n} photo(s) matching “{subject}”."
    if not _plain_total(question):
        return None  # a narrowing / relational count we cannot compute deterministically → agent
    n = count_photos(conn, owner_id, "")
    return f"You have {n} photo(s) in your library."


def count_photos(conn: sqlite3.Connection, owner_id: int, query: str) -> int:
    """How many photos match `query` — a real keyword (FTS) count over captions
    and tags, never a top-k KNN dump. An empty query or "all" answers the total
    photo count (§10) — this is what fixes chat confabulating a total from the
    handful of retrieved candidates. A query of only the owner's people names counts
    the photos that hold every one of them (§10 *Chat by person*)."""
    named = _only_people(conn, owner_id, query)
    if named is not None:
        return len(photos_of_people(conn, owner_id, named.person_ids))
    q = query.strip().lower()
    if not q or q == "all":
        return conn.execute(
            "SELECT COUNT(*) AS n FROM photos WHERE owner_id = ?", (owner_id,)
        ).fetchone()["n"]
    return len(keyword_search(conn, owner_id, query, k=1_000_000))


def list_memories(conn: sqlite3.Connection, owner_id: int) -> list[dict]:
    """This owner's memories: name, date (its earliest photo), and size (§10, §11)."""
    rows = conn.execute(
        "SELECT g.name AS name,"
        " (SELECT MIN(p.shot_at) FROM group_photos gp JOIN photos p ON p.id = gp.photo_id"
        "  WHERE gp.group_id = g.id) AS date,"
        " (SELECT COUNT(*) FROM group_photos gp WHERE gp.group_id = g.id) AS size"
        " FROM groups g WHERE g.owner_id = ? AND g.kind = 'memory' ORDER BY g.id",
        (owner_id,),
    ).fetchall()
    return [{"name": r["name"], "date": r["date"], "size": r["size"]} for r in rows]


_MEMORY_INTENT = re.compile(r"\bmemor(?:y|ies)\b", re.IGNORECASE)
# Words to drop when turning "find memory in borjomi" into the FTS term "borjomi".
# `all/every/each/list` are quantifiers, never a memory's name — dropping them is
# what keeps "show me ALL my memories" from FTS-searching for a memory called
# "all" (which matches nothing) and confabulating "no memory matches 'all'".
_MEMORY_STOP = re.compile(
    r"\b(find|show|open|display|give|get|see|list|me|us|my|any|some|one|all|every|"
    r"each|of|the|a|an|please|in|on|at|from|about|with|memory|memories|which|what|"
    r"where|is|are|do|does|i|have|there)\b",
    re.IGNORECASE,
)
# A plural / "all" memory request — show EVERY memory, not one. Plural "memories"
# alone counts (bare "show me my memories"), as do the quantifiers "all/every/each"
# and "list". A specific narrowing term (non-empty `_memory_terms`) overrides this.
_ALL_MEMORIES = re.compile(r"\b(all|every|each|list)\b|\bmemories\b", re.IGNORECASE)


def is_memory_show(question: str) -> bool:
    """True for "find/show me a memory" questions — a memory to display, not a
    count. "How many memories" is a count and stays with the aggregate facts."""
    return bool(_MEMORY_INTENT.search(question)) and not is_aggregate_question(question)


def _memory_terms(question: str) -> str:
    """The searchable remainder of a memory question — "find memory in borjomi" ->
    "borjomi". Empty means a generic "show me a memory" (no place/name given)."""
    return " ".join(_MEMORY_STOP.sub(" ", question).split())


def find_memories(
    conn: sqlite3.Connection, owner_id: int, query: str, k: int = 3
) -> list[dict]:
    """This owner's memories best-matching `query` by FTS over name/description,
    best first, each with its cover photo ids to show (§10, §11).

    A non-empty `query` that matches nothing returns [] — an honest "no such
    memory", never an unrelated one. An empty `query` ("show me a memory") returns
    the largest memories so the request always yields something."""
    text = query.strip()
    if text:
        match = '"' + text.replace('"', '""') + '"'  # phrase-wrap: punctuation never breaks MATCH
        try:
            rows = conn.execute(
                _MEMORY_SELECT
                + " JOIN memory_fts f ON f.rowid = g.id"
                " WHERE memory_fts MATCH ? AND g.owner_id = ? AND g.kind = 'memory'"
                " ORDER BY bm25(memory_fts) LIMIT ?",
                (match, owner_id, k),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
    else:
        rows = conn.execute(
            _MEMORY_SELECT
            + " WHERE g.owner_id = ? AND g.kind = 'memory' ORDER BY size DESC, g.id LIMIT ?",
            (owner_id, k),
        ).fetchall()
    memories: list[dict] = []
    for r in rows:
        photo_ids = [
            row["photo_id"] for row in conn.execute(
                "SELECT photo_id FROM group_photos WHERE group_id = ? ORDER BY rank LIMIT 12",
                (r["id"],),
            )
        ]
        memories.append({
            "id": r["id"], "name": r["name"], "description": r["description"] or "",
            "date": r["date"], "size": r["size"], "photo_ids": photo_ids,
        })
    return memories


_MEMORY_SELECT = (
    "SELECT g.id AS id, g.name AS name, g.description AS description,"
    " (SELECT MIN(p.shot_at) FROM group_photos gp JOIN photos p ON p.id = gp.photo_id"
    "  WHERE gp.group_id = g.id) AS date,"
    " (SELECT COUNT(*) FROM group_photos gp WHERE gp.group_id = g.id) AS size"
    " FROM groups g"
)


def memories_for_show(
    conn: sqlite3.Connection, owner_id: int, question: str
) -> list[dict]:
    """The memories a "find/show me … memory/memories" question refers to (§10).

    Returns the full memory dicts — id, name, description, photo_ids — so the chat
    UI can render each as its own Organize memory card and link into its grid:

    - a narrowing term ("… borjomi") → the one best-matching memory (or [] on a miss);
    - a plural / "all" request ("show me all my memories", "list my memories") → EVERY
      memory, largest first;
    - a bare singular "show me a memory" → the largest one.

    Empty list when the question is not about showing a memory, or matches none."""
    if not is_memory_show(question):
        return []
    terms = _memory_terms(question)
    if terms:
        return find_memories(conn, owner_id, terms, k=1)
    if _ALL_MEMORIES.search(question):
        return find_memories(conn, owner_id, "", k=1_000)
    return find_memories(conn, owner_id, "", k=1)


def count_periods(conn: sqlite3.Connection, owner_id: int, grain: str) -> tuple[int, list[str]]:
    """Distinct month/year buckets with photos — count and the list, oldest first
    (§10). `grain` is "month" or "year"."""
    length = 4 if grain == "year" else 7
    rows = conn.execute(
        f"SELECT DISTINCT substr(shot_at, 1, {length}) AS bucket FROM photos"
        " WHERE owner_id = ? AND shot_at IS NOT NULL ORDER BY bucket",
        (owner_id,),
    ).fetchall()
    buckets = [row["bucket"] for row in rows]
    return len(buckets), buckets


def _turn(
    client: InferenceClient, model: str, messages: list[dict], force: bool
) -> dict | None:
    """One model turn -> parsed JSON dict, or None if the output is unusable.

    The tool-call is schema-constrained (`_TOOL_CALL_SCHEMA`) so the model cannot
    emit malformed JSON or a tool that does not exist. A backend that rejects the
    schema falls back to a plain call — the `{...}` extraction below still guards
    output either way, so the loop degrades rather than breaks."""
    turn_messages = messages
    if force:
        turn_messages = [*messages, {"role": "user", "content": "Answer now (action=answer)."}]
    try:
        raw = client.complete(
            model, turn_messages, timeout=60.0, json_schema=_TOOL_CALL_SCHEMA,
            temperature=0, max_tokens=_ROUTING_MAX_TOKENS,
        )
    except Exception:  # noqa: BLE001 — backend without structured output → plain call
        raw = client.complete(
            model, turn_messages, timeout=60.0, temperature=0,
            max_tokens=_ROUTING_MAX_TOKENS,
        )
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    parsed = json.loads(raw[start : end + 1])
    return parsed if isinstance(parsed, dict) else None


# --- Fully-agentic path (direct answers OFF, §10) -----------------------------
# When the user turns the deterministic direct-DB step OFF, EVERY question — counts,
# memory-show, periods, photo search — runs through this bounded tool loop instead.
# The model gets REAL tools (count/list/periods are actual DB reads, search is SigLIP
# image↔text), gathers facts + candidate photos, then a final grounded answer streams
# from those facts. A count is a number the model asked for, never one inferred from
# the handful of retrieved photos (the "8 photos" bug direct_answer also guards).
# The loop's FIRST decision is on-topic-or-not: a question about the world answers with
# no tool at all. That is not politeness — `search` is the only op that needs SigLIP,
# and on the 8 GB board SigLIP and gemma cannot be co-resident (§8.1), so one stray
# search costs a gemma evict + llama-server respawn mid-answer.
_AGENTIC_SYSTEM = (
    "You are an agent for a personal photo app. Every tool reads the user's OWN "
    "library — their photos and their saved memories — and NOTHING else.\n"
    "STEP 1, always: is this message about the user's own photos or memories?\n"
    '- NO — general knowledge, facts about the world, advice, chit-chat, or anything '
    'not in their library: reply {"action":"answer"} IMMEDIATELY and call NO tool. '
    'You answer it yourself from what you know. "How many regions are in Russia" is '
    "about the world, not about their photos — do NOT search, do NOT count.\n"
    "- YES: use tools to get REAL data before answering — never guess a count or "
    "invent a photo. One JSON action per step; pick the tool whose result actually "
    "answers the question:\n"
    '- {"action":"count_photos","query":"..."} — how MANY photos match a phrase '
    "(e.g. 'dog'); empty query = the whole-library total. Use this for any 'how "
    "many photos' / 'number of photos' question. Returns a number, not photos.\n"
    '- {"action":"list_memories"} — the user\'s saved memories with their sizes. Use '
    "this for ANY question about memories, INCLUDING 'how many memories' — count the "
    "returned list yourself (there is no count tool for memories).\n"
    '- {"action":"count_periods","grain":"month"|"year"} — how many distinct '
    "months/years have photos. Use for 'how many months/years'.\n"
    '- {"action":"search","query":"..."} — fetch candidate PHOTOS matching a phrase, '
    "to SHOW them. This one runs the image-search model, so it is by far the most "
    "EXPENSIVE tool: use it ONLY when the user wants to SEE their own photos of "
    "something. Never for a count, never for a question about the world.\n"
    '- {"action":"answer","query":null} — you have gathered enough (or there was '
    "nothing to gather); stop. Do NOT write the answer here — the answer is written "
    "in a later step.\n"
    "`query` is a SHORT search phrase (a few words) or null. It is NEVER a sentence "
    "and NEVER your answer to the user.\n"
    "When in doubt, prefer answering over calling a tool. Reply with ONLY the JSON "
    "object."
)

_AGENTIC_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {
            "type": "string",
            "enum": ["search", "count_photos", "list_memories", "count_periods", "answer"],
        },
        "query": {"type": ["string", "null"]},
        "grain": {"type": ["string", "null"], "enum": ["month", "year", None]},
    },
    "required": ["action", "query", "grain"],
}


def agentic_gather(
    conn: sqlite3.Connection,
    embedder: Embedder,
    client: InferenceClient,
    model: str,
    owner_id: int,
    question: str,
    *,
    max_rounds: int = 4,
    prime: bool = False,
    prime_as_evidence: bool = False,
) -> tuple[str, bool]:
    """Fully-agentic direct-OFF path (§10): the model calls REAL count/search tools,
    then we build a grounded block for the final answer. Returns (block, grounded);
    `grounded` False means nothing was gathered, so the caller answers from general
    knowledge. Any failure degrades to whatever was gathered so far — never raises.

    `prime` retrieves the photo pool BEFORE the model runs, making the turn
    `siglip → gemma` — ONE model swap instead of `gemma → siglip → gemma`, which on
    the jetson costs an extra ~9 s `llama-server` reload (§8.1).

    **It is opt-in, and the caller passes it only under guardrails.** Priming is a
    bet that this question needs photos. Under guardrails that bet always wins —
    off-topic messages are refused, so anything answered is about the library. With
    guardrails OFF it frequently loses: "how many planets are in the solar system"
    needs no photos, and priming would evict an already-resident gemma to load
    SigLIP, then reload gemma to answer — two swaps bought for a search that never
    happens. So by default the loop's own STEP 1 decides first, and SigLIP is woken
    only if the model actually calls `search`.
    """
    messages = [
        {"role": "system", "content": _AGENTIC_SYSTEM},
        {"role": "user", "content": question},
    ]
    facts: list[str] = []
    photo_ids: list[int] = []
    seen: set[int] = set()
    # How well the IMAGE model matched each photo, so the answer prompt can weigh
    # visual evidence the caption never mentions (design §10).
    strengths: dict[int, float] = {}
    # Kept OUT of `photo_ids`: these are candidates the `search` tool will serve
    # from, NOT evidence. Folding them straight in would make `grounded` true for
    # every message, so a general question would be answered as if photos mattered.
    primed: list[int] | None = None
    if prime:
        named = people_in_text(conn, owner_id, question)
        try:
            if named.person_ids:
                # A person's photos carry no image-match strength to show (§10).
                primed = search_library(conn, embedder, owner_id, question, k=10)
            else:
                scored = search_photos_scored(conn, embedder, owner_id, question, k=10)
                primed = [pid for pid, _ in scored]
                strengths.update(dict(scored))
        except Exception:  # noqa: BLE001 — priming is an optimisation, never a requirement
            # A failed image search is not "no photos": a person's photos need no model.
            primed = photos_of_people(conn, owner_id, named.person_ids)[:10]
        if prime_as_evidence and primed:
            # The question SAID "show me photos of X", so the retrieved photos are
            # the answer — they must not wait for the model to ask for them. Asked
            # "find me all photos with dog", gemma4-E2B called `count_photos` and
            # never called `search`, so the pool sat unused, the gathered block was
            # just `count: 1 photo(s)`, and the model invented a photo id and a
            # caption to fill the gap. Grounding on what retrieval actually returned
            # removes the gap. Safe because the caller only sets this for an
            # explicit show request (`is_photo_show`), never for a general question.
            for pid in primed:
                if pid not in seen:
                    seen.add(pid)
                    photo_ids.append(pid)
            primed = None
        elif prime_as_evidence and named.person_ids:
            facts.append("No photos matched.")
            primed = None
    try:
        for round_no in range(max_rounds):
            turn = _agentic_turn(client, model, messages, force=round_no == max_rounds - 1)
            if turn is None or turn.get("action") == "answer":
                break
            if turn.get("action") == "search" and primed is not None:
                # Serve the FIRST search from the pool retrieved before the model
                # woke — even when it is empty. Re-embedding here would evict gemma
                # and pay a ~9 s reload to bring it back (§8.1), and the question was
                # already embedded (lower-cased) so a second pass rarely finds more.
                ids, primed = primed, None
                for pid in ids:
                    if pid not in seen:
                        seen.add(pid)
                        photo_ids.append(pid)
                if not ids and people_in_text(conn, owner_id, question).person_ids:
                    facts.append("No photos matched.")
                result = _summarise(conn, owner_id, ids)
            else:
                result = _run_agentic_tool(
                    conn, embedder, owner_id, turn, photo_ids, seen, facts
                )
            messages.append({"role": "assistant", "content": json.dumps(turn)})
            messages.append({"role": "user", "content": result})
    except Exception:  # noqa: BLE001, S110 — degrade to what we gathered; never crash chat
        pass
    parts = list(facts)
    if photo_ids:
        parts.append(build_context(conn, photo_ids, strengths=strengths))
    grounded = bool(facts or photo_ids)
    return ("\n".join(parts) if grounded else ""), grounded


def _run_agentic_tool(
    conn: sqlite3.Connection,
    embedder: Embedder,
    owner_id: int,
    turn: dict,
    photo_ids: list[int],
    seen: set[int],
    facts: list[str],
) -> str:
    """Run one agentic tool; append its result to `facts`/`photo_ids` and return a
    short line for the model's next turn. Search widens the candidate pool; the three
    count tools produce REAL numbers as fact lines the final answer states verbatim.

    The turn's FIRST search never reaches here — `agentic_gather` serves it from the
    pool it retrieved before the model woke, which is what keeps SigLIP on one side
    of the turn (§8.1). A later search, with a genuinely different query, lands here
    and pays the swap.
    """
    action = turn.get("action")
    if action == "search":
        query = turn.get("query")
        ids = (
            search_library(conn, embedder, owner_id, query, k=10)
            if isinstance(query, str) and query
            else []
        )
        for pid in ids:
            if pid not in seen:
                seen.add(pid)
                photo_ids.append(pid)
        # A named person with no photo is an answer, not a miss (§10 *Chat by person*).
        if (not ids and isinstance(query, str) and "No photos matched." not in facts
                and people_in_text(conn, owner_id, query).person_ids):
            facts.append("No photos matched.")
        return _summarise(conn, owner_id, ids)
    if action == "count_photos":
        query = (turn.get("query") or "").strip()
        n = count_photos(conn, owner_id, query)
        line = f"count: {n} photo(s)" + (f' matching "{query}"' if query else " in the library")
        facts.append(line)
        return line
    if action == "list_memories":
        mems = list_memories(conn, owner_id)
        line = "memories: " + (
            "; ".join(f"{m['name']} ({m['size']} photos)" for m in mems) or "none"
        )
        facts.append(line)
        return line
    if action == "count_periods":
        grain = "year" if (turn.get("grain") or "").startswith("year") else "month"
        n, _ = count_periods(conn, owner_id, grain)
        line = f"{grain}(s) with photos: {n}"
        facts.append(line)
        return line
    return "no result"


def _agentic_turn(
    client: InferenceClient, model: str, messages: list[dict], force: bool
) -> dict | None:
    """One agentic tool-selection turn -> parsed dict, or None. Schema-constrained;
    a backend without structured output falls back to a plain call. `force` nudges the
    last round to stop gathering (action=answer).

    Temp 0 and a hard `_ROUTING_MAX_TOKENS` cap, like every routing call: this decides
    a tool, it does not write prose."""
    turn_messages = messages
    if force:
        turn_messages = [*messages, {"role": "user", "content": "Answer now (action=answer)."}]
    try:
        raw = client.complete(
            model, turn_messages, timeout=60.0, json_schema=_AGENTIC_SCHEMA,
            temperature=0, max_tokens=_ROUTING_MAX_TOKENS,
        )
    except Exception:  # noqa: BLE001 — backend without structured output → plain call
        raw = client.complete(
            model, turn_messages, timeout=60.0, temperature=0,
            max_tokens=_ROUTING_MAX_TOKENS,
        )
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    parsed = json.loads(raw[start : end + 1])
    return parsed if isinstance(parsed, dict) else None
