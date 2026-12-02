import sqlite3

from albums.base import Album
from i18n import DEFAULT as DEFAULT_LANGUAGE


class TributesOrganizer:
    name = "tributes"
    label = "Tributes"

    def organize(
        self, conn: sqlite3.Connection, owner_id: int, grain: str | None = None,
        *, language: str = DEFAULT_LANGUAGE,
    ) -> list[Album]:
        """The owner's tributes, keyed like memories (`memory-<index>`) so a tribute
        plays at /feed/<key> (§11, §11.1). `grain` is ignored."""
        return []
