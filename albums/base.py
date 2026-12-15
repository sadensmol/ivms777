import hashlib
import sqlite3
from dataclasses import dataclass, field
from typing import Protocol

from i18n import DEFAULT as DEFAULT_LANGUAGE


@dataclass(frozen=True)
class Album:
    """A group of photos with a human title and a factual description.

    `description` is computed from data we already have (dates, cameras, counts,
    GPS). A richer AI-written "story" is added once the caption/LLM model lands —
    see docs/design.md §11.
    """

    key: str                       # stable, url-safe id within an organization
    title: str
    description: str
    photo_ids: list[int]
    cover_id: int
    meta: dict[str, str] = field(default_factory=dict)  # e.g. {"kind": "date"}

    @property
    def size(self) -> int:
        return len(self.photo_ids)

    @property
    def fingerprint(self) -> str:
        """What a card shows of this album — its title and its photos in order — as a short
        digest. Keys are positions in a list that moves (§11), so an action from a card
        sends this to prove the album is still the one the owner saw (§3.2)."""
        shown = f"{self.title}\n{','.join(str(pid) for pid in self.photo_ids)}"
        return hashlib.sha256(shown.encode("utf-8")).hexdigest()[:16]


class Organizer(Protocol):
    """Turns a library into albums by one organizing principle."""

    name: str      # url value, e.g. "date"
    label: str     # dropdown label, e.g. "By date"

    def organize(
        self, conn: sqlite3.Connection, owner_id: int, grain: str | None = None,
        *, language: str = DEFAULT_LANGUAGE,
    ) -> list[Album]:
        """Group the library into albums. `grain` is an organizer-specific
        sub-option (only ByDateOrganizer uses it); others ignore it. `language` is
        the UI language of the titles and descriptions (design §13.2); the stage-2
        plan never passes it, so its folder names stay English."""
        ...
