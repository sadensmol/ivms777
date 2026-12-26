import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field

NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%SZ','now')"
# A memory about one person (§11). It is built on its own, so a rebuild of the memories
# leaves it alone.
TRIBUTE_KIND = "tribute"
_NOT_TRIBUTE_SQL = "COALESCE(json_extract(params, '$.kind'), '') != ?"
# A memory id is never reused (§6): a stale page deletes by id, so a new memory takes an
# id above every live one and above every deleted one (`groups_id_floor`).
_NEW_ID_SQL = ("(SELECT max(COALESCE((SELECT max(id) FROM groups), 0),"
               " COALESCE((SELECT last_id FROM groups_id_floor), 0)) + 1)")


@dataclass(frozen=True)
class MemoryText:
    title: str
    description: str


@dataclass(frozen=True)
class Memory:
    title: str
    description: str
    photo_ids: list[int]   # cover first
    signature: str
    # event = a time/place-bounded happening, theme = a thread across time (§11).
    # Stage 2 gives the file to the event and makes a theme a description-only
    # folder (§12), so the kind has to survive the round-trip through `params`.
    kind: str = "event"
    # The title and description in each film language other than English (§11.1).
    texts: Mapping[str, MemoryText] = field(default_factory=dict)
    # A tribute (kind "tribute", §11) is about one person; every other memory has none.
    person_id: int | None = None
    person_name: str | None = None
    # The owner's story a tribute was told from (§11); "" for every other memory.
    prompt: str = ""

    def text(self, language: str) -> MemoryText:
        """The title and description in `language`, else the English ones (§13.2)."""
        return self.texts.get(language) or MemoryText(self.title, self.description)


def add_tribute(conn: sqlite3.Connection, owner_id: int, memory: Memory) -> int:
    """Store ONE tribute beside the owner's memories and return its group id (§11).

    Unlike `replace_memories` it touches no other memory, so their ids, notes and films
    stay."""
    conn.execute("BEGIN")
    try:
        cursor = conn.execute(
            "INSERT INTO groups(id, owner_id, kind, name, description, params, status, created_at)"
            f" VALUES ({_NEW_ID_SQL}, ?, 'memory', ?, ?, ?, 'accepted', {NOW_SQL})",
            (owner_id, memory.title, memory.description,
             json.dumps(_params(memory), ensure_ascii=False)),
        )
        group_id = int(cursor.lastrowid)
        conn.execute(
            "INSERT INTO memory_fts(rowid, name, description) VALUES (?, ?, ?)",
            (group_id, memory.title, memory.description),
        )
        conn.executemany(
            "INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
            [(group_id, pid, rank) for rank, pid in enumerate(memory.photo_ids)],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return group_id


def delete_memory(conn: sqlite3.Connection, owner_id: int, group_id: int) -> bool:
    """Delete ONE of the owner's memories, a tribute included, and say whether one went (§11).

    Its photo order, films, notes, narrator choices, idea and narration drafts cascade
    from the row; only the chat search entry has no foreign key."""
    conn.execute("BEGIN")
    try:
        conn.execute(
            "DELETE FROM memory_fts WHERE rowid IN"
            " (SELECT id FROM groups WHERE id = ? AND owner_id = ? AND kind = 'memory')",
            (group_id, owner_id),
        )
        cursor = conn.execute(
            "DELETE FROM groups WHERE id = ? AND owner_id = ? AND kind = 'memory'",
            (group_id, owner_id),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return cursor.rowcount == 1


def memory_text(conn: sqlite3.Connection, group_id: int, language: str) -> MemoryText:
    """The memory's title and description in `language`, else the English ones.

    A memory built before it had texts in other languages has none, so it reads in
    English. Raises LookupError when `group_id` is not a memory."""
    row = _memory_row(conn, group_id)
    return _stored_text(row, language) or MemoryText(title=row["name"],
                                                     description=row["description"])


def stored_memory_text(conn: sqlite3.Connection, group_id: int, language: str) -> MemoryText | None:
    """The memory's title and description stored for `language`, or None when it has none.
    Raises LookupError when `group_id` is not a memory."""
    return _stored_text(_memory_row(conn, group_id), language)


def save_memory_text(
    conn: sqlite3.Connection, group_id: int, language: str, text: MemoryText, *,
    written_from: MemoryText,
) -> bool:
    """Store `text` as the memory's title and description in `language`, beside its other
    settings, only while its English ones are still `written_from`.

    False, and nothing stored, when the memory was retold meanwhile or is gone (§11)."""
    try:
        row = _memory_row(conn, group_id)
    except LookupError:
        return False
    if MemoryText(row["name"], row["description"]) != written_from:
        return False
    params = json.loads(row["params"] or "{}")
    params["texts"] = params.get("texts", {}) | _params_texts({language: text})
    cursor = conn.execute(
        "UPDATE groups SET params = ? WHERE id = ? AND kind = 'memory'"
        " AND name = ? AND COALESCE(description, '') = ? AND params IS ?",
        (json.dumps(params, ensure_ascii=False), group_id, written_from.title,
         written_from.description, row["params"]),
    )
    return cursor.rowcount == 1


def _memory_row(conn: sqlite3.Connection, group_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT name, COALESCE(description, '') AS description, params FROM groups"
        " WHERE id = ? AND kind = 'memory'",
        (group_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"no memory {group_id}")
    return row


def _stored_text(row: sqlite3.Row, language: str) -> MemoryText | None:
    return _parsed_texts(json.loads(row["params"] or "{}")).get(language)


def _parsed_texts(params: Mapping[str, object]) -> dict[str, MemoryText]:
    """The stored texts in other languages; a malformed one is left out."""
    stored = params.get("texts")
    texts: dict[str, MemoryText] = {}
    for language, text in (stored.items() if isinstance(stored, dict) else ()):
        if not isinstance(text, dict):
            continue
        title, description = text.get("title"), text.get("description")
        if isinstance(title, str) and isinstance(description, str):
            texts[language] = MemoryText(title=title, description=description)
    return texts


def _params(memory: Memory) -> dict[str, object]:
    params: dict[str, object] = {"signature": memory.signature, "kind": memory.kind}
    if memory.texts:
        params["texts"] = _params_texts(memory.texts)
    if memory.person_id is not None:
        params["person_id"] = memory.person_id
        params["person_name"] = memory.person_name
    if memory.prompt:
        params["prompt"] = memory.prompt
    return params


def _params_texts(texts: Mapping[str, MemoryText]) -> dict[str, dict[str, str]]:
    return {language: {"title": text.title, "description": text.description}
            for language, text in texts.items()}


def tribute_person(conn: sqlite3.Connection, group_id: int) -> tuple[int, str] | None:
    """The person id and name a tribute was written about, or None when `group_id` is
    not a tribute."""
    row = conn.execute("SELECT params FROM groups WHERE id = ? AND kind = 'memory'",
                       (group_id,)).fetchone()
    params = json.loads(row["params"] or "{}") if row is not None else {}
    person_id, name = params.get("person_id"), params.get("person_name")
    if params.get("kind") != TRIBUTE_KIND or not isinstance(person_id, int) or not name:
        return None
    return person_id, str(name)


def tribute_prompt(conn: sqlite3.Connection, group_id: int) -> str:
    """The story a tribute was told from, or "" when it has none or is no tribute."""
    row = conn.execute("SELECT params FROM groups WHERE id = ? AND kind = 'memory'",
                       (group_id,)).fetchone()
    params = json.loads(row["params"] or "{}") if row is not None else {}
    prompt = params.get("prompt")
    if params.get("kind") != TRIBUTE_KIND or not isinstance(prompt, str):
        return ""
    return prompt


def current_signature(conn: sqlite3.Connection, owner_id: int) -> str:
    """A cheap fingerprint of the owner's captioned library — count + newest
    updated_at. A rebuild is skipped when this still matches the stored one."""
    row = conn.execute(
        "SELECT count(*) AS n, COALESCE(max(updated_at), '') AS m"
        " FROM photos WHERE owner_id = ? AND caption IS NOT NULL AND media_type = 'image'",
        (owner_id,),
    ).fetchone()
    return f"{row['n']}:{row['m']}"


def stored_signature(conn: sqlite3.Connection, owner_id: int) -> str | None:
    # A tribute is written on its own (§11): its signature says nothing about whether
    # the memories were built against this library.
    row = conn.execute(
        "SELECT params FROM groups WHERE owner_id = ? AND kind = 'memory'"
        f" AND {_NOT_TRIBUTE_SQL} ORDER BY id LIMIT 1",
        (owner_id, TRIBUTE_KIND),
    ).fetchone()
    if row is None:
        return None
    return json.loads(row["params"] or "{}").get("signature")


def replace_memories(conn: sqlite3.Connection, owner_id: int, memories: list[Memory]) -> None:
    """Atomically swap the owner's memories, so the tab never shows a half build.

    Tributes are not part of the build (§11): they keep their rows, ids, notes and films.

    Each memory's name + description is also (re)indexed into `memory_fts` so chat
    can find a memory by place/occasion/name (§10, §11). The FTS rows are keyed by
    the group id, so they are cleared before the old groups are deleted and
    re-inserted alongside the new groups — index and memories rebuild in lockstep.
    """
    conn.execute("BEGIN")
    try:
        conn.execute(
            "DELETE FROM memory_fts WHERE rowid IN"
            " (SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'"
            f" AND {_NOT_TRIBUTE_SQL})",
            (owner_id, TRIBUTE_KIND),
        )
        conn.execute(
            f"DELETE FROM groups WHERE owner_id = ? AND kind = 'memory' AND {_NOT_TRIBUTE_SQL}",
            (owner_id, TRIBUTE_KIND),
        )
        for memory in memories:
            cursor = conn.execute(
                "INSERT INTO groups(id, owner_id, kind, name, description, params, status, created_at)"
                f" VALUES ({_NEW_ID_SQL}, ?, 'memory', ?, ?, ?, 'accepted', {NOW_SQL})",
                (owner_id, memory.title, memory.description,
                 json.dumps(_params(memory), ensure_ascii=False)),
            )
            group_id = int(cursor.lastrowid)
            conn.execute(
                "INSERT INTO memory_fts(rowid, name, description) VALUES (?, ?, ?)",
                (group_id, memory.title, memory.description),
            )
            conn.executemany(
                "INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
                [(group_id, pid, rank) for rank, pid in enumerate(memory.photo_ids)],
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def rewrite_memory(conn: sqlite3.Connection, group_id: int, memory: Memory) -> None:
    """Replace ONE memory's title, description and photo order, in place.

    In place matters. `replace_memories` drops every memory and inserts fresh rows, so
    it takes the group ids with it — and `memory_notes` cascades on those (§11.3). The
    viewer's own words about a memory must survive it being retold; they are the input
    to the next telling.

    What does NOT survive is the film: the memory it narrated no longer exists in that
    shape, so every stored presentation for this group is dropped and must be prepared
    again (§11.1). Its edited narration goes too, in every language: its photographs,
    cards and score plan were made for the old telling.
    """
    # The signature and kind stay; the texts in other languages are the retold ones, so a
    # language the retelling could not write reads in English (§11).
    row = conn.execute("SELECT params FROM groups WHERE id = ? AND kind = 'memory'",
                       (group_id,)).fetchone()
    params = json.loads(row["params"] or "{}") if row is not None else {}
    params.pop("texts", None)
    if memory.texts:
        params["texts"] = _params_texts(memory.texts)
    if memory.person_id is not None:
        params["person_id"] = memory.person_id
        params["person_name"] = memory.person_name
    if memory.prompt:
        params["prompt"] = memory.prompt
    conn.execute(
        "UPDATE groups SET name = ?, description = ?, params = ?"
        " WHERE id = ? AND kind = 'memory'",
        (memory.title, memory.description, json.dumps(params, ensure_ascii=False), group_id),
    )
    conn.execute("DELETE FROM group_photos WHERE group_id = ?", (group_id,))
    conn.executemany(
        "INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
        [(group_id, pid, rank) for rank, pid in enumerate(memory.photo_ids)],
    )
    conn.execute("DELETE FROM memory_presentations WHERE group_id = ?", (group_id,))
    conn.execute("DELETE FROM narration_drafts WHERE group_id = ?", (group_id,))
    _reindex_memory(conn, group_id, memory)


def _reindex_memory(conn: sqlite3.Connection, group_id: int, memory: Memory) -> None:
    """Keep the FTS row in step with the retold memory, so chat can still find it."""
    conn.execute("DELETE FROM memory_fts WHERE rowid = ?", (group_id,))
    conn.execute(
        "INSERT INTO memory_fts(rowid, name, description) VALUES (?, ?, ?)",
        (group_id, memory.title, memory.description),
    )


def main_photo_ids_for_group(conn: sqlite3.Connection, group_id: int) -> list[int]:
    """This memory's photographs that are no near-duplicate member (§6.1), in its stored
    order: what a retelling is told from."""
    return [
        int(row["photo_id"])
        for row in conn.execute(
            "SELECT gp.photo_id FROM group_photos gp JOIN photos p ON p.id = gp.photo_id"
            " WHERE gp.group_id = ? AND p.duplicate_of IS NULL ORDER BY gp.rank",
            (group_id,),
        )
    ]


def photo_ids_for_group(conn: sqlite3.Connection, group_id: int) -> list[int]:
    """This memory's photographs, in its own stored order."""
    return [
        int(row["photo_id"])
        for row in conn.execute(
            "SELECT photo_id FROM group_photos WHERE group_id = ? ORDER BY rank",
            (group_id,),
        )
    ]


def album_key_for_group(
    conn: sqlite3.Connection, owner_id: int, group_id: int
) -> str | None:
    """The Organize album key (`memory-<index>`) for a memory `group_id` — its
    position in `read_memories` order (size desc, then id). Chat uses it to link
    into the very same memory grid the Organize tab shows, so a memory drilled into
    from chat pages exactly like one drilled into from Organize (§10, §13.1). The
    ordering MUST match `read_memories`/`MemoriesOrganizer`; both live here.

    None when the group is not this owner's memory."""
    rows = conn.execute(
        "SELECT g.id,"
        " (SELECT count(*) FROM group_photos gp WHERE gp.group_id = g.id) AS n"
        " FROM groups g WHERE g.owner_id = ? AND g.kind = 'memory'"
        " ORDER BY n DESC, g.id",
        (owner_id,),
    ).fetchall()
    for index, row in enumerate(rows):
        if row["id"] == group_id:
            return f"memory-{index}"
    return None


def read_memories(conn: sqlite3.Connection, owner_id: int) -> list[Memory]:
    rows = conn.execute(
        "SELECT g.id, g.name, g.description, g.params,"
        " (SELECT count(*) FROM group_photos gp WHERE gp.group_id = g.id) AS n"
        " FROM groups g WHERE g.owner_id = ? AND g.kind = 'memory'"
        " ORDER BY n DESC, g.id",
        (owner_id,),
    ).fetchall()
    memories: list[Memory] = []
    for row in rows:
        photo_ids = [
            r["photo_id"] for r in conn.execute(
                "SELECT photo_id FROM group_photos WHERE group_id = ? ORDER BY rank",
                (row["id"],),
            )
        ]
        params = json.loads(row["params"] or "{}")
        memories.append(Memory(row["name"], row["description"], photo_ids,
                               params.get("signature", ""),
                               params.get("kind", "event"),
                               texts=_parsed_texts(params),
                               person_id=params.get("person_id"),
                               person_name=params.get("person_name"),
                               prompt=params.get("prompt") or ""))
    return memories


def group_id_for_album_key(
    conn: sqlite3.Connection, owner_id: int, key: str
) -> int | None:
    """The memory `group_id` behind an Organize album key (`memory-<index>`) — the
    inverse of `album_key_for_group`, and it lives beside it for the same reason: the
    ordering (size desc, then id) MUST match `read_memories`, and ONE file owns it.
    The feed resolves `/feed/memory-3` to a row through this (§11.1).

    None when the key names no memory of this owner."""
    rows = conn.execute(
        "SELECT g.id,"
        " (SELECT count(*) FROM group_photos gp WHERE gp.group_id = g.id) AS n"
        " FROM groups g WHERE g.owner_id = ? AND g.kind = 'memory'"
        " ORDER BY n DESC, g.id",
        (owner_id,),
    ).fetchall()
    for index, row in enumerate(rows):
        if f"memory-{index}" == key:
            return int(row["id"])
    return None
