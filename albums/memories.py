import sqlite3

from albums.base import Album
from albums.memory_store import TRIBUTE_KIND, read_memories
from i18n import DEFAULT as DEFAULT_LANGUAGE


class MemoriesOrganizer:
    name = "memories"
    label = "Memories"

    def organize(
        self, conn: sqlite3.Connection, owner_id: int, grain: str | None = None,
        *, language: str = DEFAULT_LANGUAGE,
    ) -> list[Album]:
        # Reads stored memories and renders instantly — no model on the page load
        # (§11). The agentic build runs offline; `grain` is ignored. Tributes have their
        # own page; the index still counts them, because the key order is one list (§11).
        albums: list[Album] = []
        for index, memory in enumerate(read_memories(conn, owner_id)):
            if memory.kind == TRIBUTE_KIND:
                continue
            albums.append(
                Album(
                    key=f"memory-{index}",
                    title=memory.text(language).title,
                    description=memory.text(language).description,
                    photo_ids=memory.photo_ids,
                    cover_id=memory.photo_ids[0],
                    meta={"kind": "memory", "memory_kind": memory.kind},
                )
            )
        return albums
