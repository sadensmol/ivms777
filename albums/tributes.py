import sqlite3

from albums.base import Album
from albums.memory_store import TRIBUTE_KIND, read_memories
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
        return [
            Album(
                key=f"memory-{index}",
                title=memory.text(language).title,
                description=memory.text(language).description,
                photo_ids=memory.photo_ids,
                cover_id=memory.photo_ids[0],
                meta={"kind": "memory", "memory_kind": memory.kind},
            )
            for index, memory in enumerate(read_memories(conn, owner_id))
            if memory.kind == TRIBUTE_KIND
        ]
