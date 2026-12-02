"""The film's idea (design §11.1): one line from the person that steers the next film.

Plain SQL, no model, no HTTP. One idea per memory, cascading with it like a note.
"""

import sqlite3
from dataclasses import dataclass
from typing import Literal

MAX_IDEA_CHARS = 1000


class IdeaTooLong(ValueError):
    def __init__(self, length: int) -> None:
        super().__init__(f"The idea is {length} characters, at most {MAX_IDEA_CHARS}.")
        self.length = length


@dataclass(frozen=True, slots=True, kw_only=True)
class IdeaSuggestion:
    kind: Literal["used", "memory"]
    text: str


def read_idea(conn: sqlite3.Connection, group_id: int) -> str:
    return ""


def set_idea(conn: sqlite3.Connection, group_id: int, text: str) -> str:
    return ""


def idea_suggestions(
    conn: sqlite3.Connection, group_id: int, language: str, current: str
) -> list[IdeaSuggestion]:
    return []
