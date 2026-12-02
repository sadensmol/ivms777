"""A tribute: a funny, birthday-style memory about one person (design §11)."""

import sqlite3
from collections.abc import Callable, Sequence

from albums.memory_store import Memory
from inference.client import InferenceClient
from ingest.people import Person

TRIBUTE_KIND = "tribute"
# The most photo lines that fit the smallest model context (albums/compose.py).
MAX_TRIBUTE_PHOTOS = 24


def tribute_photos(conn: sqlite3.Connection, owner_id: int, person_id: int) -> list[int]:
    """The person's captioned photos for a tribute, oldest first: at most
    MAX_TRIBUTE_PHOTOS, spread evenly over all of them, the oldest and newest always in."""
    return []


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
) -> Memory | None:
    """Write the tribute about `person` from `photo_ids`.

    `progress(stage, percent)` reports each step; `cancelled()` is checked between the
    model calls. None when the job was cancelled or no usable tribute came back."""
    return None
