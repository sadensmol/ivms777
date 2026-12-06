"""Row builders and page readers of the near-duplicate stack QA tests (TECH-64)."""

import math
import re
import sqlite3
from datetime import UTC, datetime
from html.parser import HTMLParser

from embedding.store import write_vector
from tests.factories import NOW, add_photo

OWNER = 1
OTHER_OWNER = 2
VECTOR_DIM = 1152
EMBED_MODEL = "siglip-qa"
DAY = "2025-07-12"

_STACK_CTX = re.compile(r"ctx=stack(?::|%3A)(\d+)")


def unit_vector(axis: int) -> list[float]:
    vector = [0.0] * VECTOR_DIM
    vector[axis] = 1.0
    return vector


def look_alike(cosine: float, axis: int) -> list[float]:
    """A unit vector whose cosine with `unit_vector(0)` is `cosine`; `axis` (not 0) picks
    the orthogonal part, so two look-alikes on different axes have a cosine of the product."""
    vector = [0.0] * VECTOR_DIM
    vector[0] = cosine
    vector[axis] = math.sqrt(1.0 - cosine * cosine)
    return vector


def shot(seconds: int) -> str:
    """A capture time `seconds` after 10:00:00 on DAY, in the `photos.shot_at` format."""
    return f"{DAY}T{10 + seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def add_indexed_photo(
    conn: sqlite3.Connection,
    photo_id: int,
    *,
    vector: list[float] | None,
    shot_at: str | None,
    owner_id: int = OWNER,
    sources: tuple[str, ...] | None = None,
    **columns: object,
) -> int:
    """An indexed photo: a thumbnail, a capture time and an image vector, as after embed.
    It was uploaded from one path unless `sources` names more."""
    add_photo(
        conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"qa-{owner_id}-{photo_id}",
        sources=sources or (f"Pictures/{photo_id}.jpg",),
        thumb_key=f"{photo_id}.jpg", shot_at=shot_at,
        embedding_model=EMBED_MODEL if vector is not None else None, **columns,
    )
    if vector is not None:
        write_vector(conn, photo_id, vector)
    return photo_id


def seed_stack(
    conn: sqlite3.Connection, *, cover_id: int, photo_ids: tuple[int, ...], owner_id: int = OWNER
) -> int:
    """A stored stack, as the stacking job leaves it (schema of design §6.3)."""
    stack_id = int(conn.execute(
        "INSERT INTO stacks(owner_id, cover_photo_id, created_at) VALUES (?, ?, ?)",
        (owner_id, cover_id, NOW),
    ).lastrowid)
    for photo_id in photo_ids:
        conn.execute(
            "INSERT INTO stack_photos(stack_id, photo_id) VALUES (?, ?)", (stack_id, photo_id)
        )
    return stack_id


def seed_running_job(
    conn: sqlite3.Connection, *, stage: str, done: int, total: int, owner_id: int = OWNER
) -> None:
    """A stacking run in progress, as the worker writes it while it runs."""
    now = datetime.now(UTC).isoformat()
    conn.execute(
        "INSERT INTO stack_runs(owner_id, state, stage, done, total, started_at, updated_at)"
        " VALUES (?, 'running', ?, ?, ?, ?, ?)",
        (owner_id, stage, done, total, now, now),
    )


def stack_sets(stacks) -> set[frozenset[int]]:
    return {frozenset(stack.photo_ids) for stack in stacks}


class _TileReader(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tiles: list[dict] = []
        self._open: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = dict(attrs)
        classes = (found.get("class") or "").split()
        if tag == "a" and "tile" in classes:
            self.tiles.append({"href": found.get("href") or "", "img": None,
                               "stack_badge": None, "stack_title": None, "dupe_badge": None})
            self._open = []
            return
        if not self.tiles or tag in ("img", "br", "input"):
            if tag == "img" and self.tiles and self.tiles[-1]["img"] is None:
                self.tiles[-1]["img"] = found.get("src")
            return
        capture = None
        if any(name.startswith("tile-stack") for name in classes):
            capture = "stack_badge"
            self.tiles[-1]["stack_title"] = found.get("title")
            self.tiles[-1]["stack_badge"] = ""
        elif "tile-badge" in classes:
            capture = "dupe_badge"
            self.tiles[-1]["dupe_badge"] = ""
        self._open.append((tag, capture))

    def handle_endtag(self, tag: str) -> None:
        if self._open and self._open[-1][0] == tag:
            self._open.pop()

    def handle_data(self, data: str) -> None:
        for _, capture in self._open:
            if capture is not None and self.tiles:
                self.tiles[-1][capture] += data


def grid_tiles(html: str) -> list[dict]:
    """Each library tile: its link, its thumbnail, its stack badge text and title, its ×N."""
    reader = _TileReader()
    reader.feed(html)
    return reader.tiles


def stack_id_of(href: str) -> int | None:
    found = _STACK_CTX.search(href)
    return int(found.group(1)) if found else None


def tile_photo_id(tile: dict) -> int:
    found = re.search(r"/photo/(\d+)", tile["href"])
    assert found is not None, f"a tile links to no photo: {tile['href']!r}"
    return int(found.group(1))
