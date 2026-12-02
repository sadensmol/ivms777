"""The film's idea (design §6, §11.1): one line from the person that steers the next film.

The person writes what the film should be about — the plot, the tone, the music they
want — on the Prepare and ↻ Regenerate forms. The next build reads it once and gives it
to the story pass, the score and the conductor. One idea per memory, in any language,
cascading with the memory like a note.

Plain SQL, no model, no HTTP.
"""

import json
import sqlite3
from dataclasses import dataclass
from typing import Literal

from albums.memory_store import memory_text

NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%SZ','now')"
# The same cap as a rephrase request (§11.3): room for a real idea, not an essay the
# story prompt has to pay for.
MAX_IDEA_CHARS = 1000


class IdeaTooLong(ValueError):
    def __init__(self, length: int) -> None:
        super().__init__(f"The idea is {length} characters, at most {MAX_IDEA_CHARS}.")
        self.length = length


@dataclass(frozen=True, slots=True, kw_only=True)
class IdeaSuggestion:
    # "used": an idea a film of this memory was made from; "memory": the memory's plot.
    kind: Literal["used", "memory"]
    text: str


def normalised(text: str) -> str:
    """Whitespace runs as single spaces, the ends trimmed."""
    return " ".join(text.split())


def read_idea(conn: sqlite3.Connection, group_id: int) -> str:
    """The memory's idea, or "" when it has none."""
    row = conn.execute("SELECT text FROM memory_ideas WHERE group_id = ?",
                       (group_id,)).fetchone()
    return row["text"] if row is not None else ""


def set_idea(conn: sqlite3.Connection, group_id: int, text: str) -> str:
    """Store the memory's idea, normalised, and return what was stored. An empty idea
    removes the row. `IdeaTooLong` over `MAX_IDEA_CHARS`, and the stored idea stays."""
    idea = normalised(text)
    if len(idea) > MAX_IDEA_CHARS:
        raise IdeaTooLong(len(idea))
    if not idea:
        conn.execute("DELETE FROM memory_ideas WHERE group_id = ?", (group_id,))
        return ""
    conn.execute(
        f"INSERT INTO memory_ideas(group_id, text, updated_at) VALUES (?, ?, {NOW_SQL})"
        f" ON CONFLICT(group_id) DO UPDATE SET text = excluded.text,"
        f" updated_at = excluded.updated_at",
        (group_id, idea),
    )
    return idea


def idea_suggestions(
    conn: sqlite3.Connection, group_id: int, language: str, current: str
) -> list[IdeaSuggestion]:
    """What the field may be filled with: the ideas this memory's films were made from,
    newest film first, then the memory's own description in `language` as its plot.
    Distinct, never blank, never the field's own value."""
    seen = {normalised(current)}
    suggestions: list[IdeaSuggestion] = []
    rows = conn.execute(
        "SELECT decisions_json FROM memory_presentations WHERE group_id = ?"
        " ORDER BY created_at DESC, language",
        (group_id,),
    )
    for row in rows:
        idea = _recorded_idea(row["decisions_json"])
        if idea and idea not in seen:
            seen.add(idea)
            suggestions.append(IdeaSuggestion(kind="used", text=idea))
    plot = memory_text(conn, group_id, language).description.strip()
    if plot and normalised(plot) not in seen:
        suggestions.append(IdeaSuggestion(kind="memory", text=plot))
    return suggestions


def _recorded_idea(decisions_json: str | None) -> str:
    """The idea a film recorded in `decisions["story"]["idea"]`, or ""."""
    try:
        decisions = json.loads(decisions_json or "{}")
    except json.JSONDecodeError:
        return ""
    story = decisions.get("story") if isinstance(decisions, dict) else None
    idea = story.get("idea") if isinstance(story, dict) else None
    return normalised(idea) if isinstance(idea, str) else ""
