import html
import math
import re
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import web.stacks_api
from albums.memory_store import Memory, replace_memories
from db.connection import connect, migrate
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from ingest.folders import (
    enqueue_folder_deletion,
    process_folder_deletions,
    process_photo_removals,
    request_photo_removal,
)
from ingest.pipeline import drain_pass
from ingest.stacks import (
    StackOutcome,
    StackParams,
    StackPhoto,
    StackRef,
    StackState,
    Tile,
    choose_cover,
    collapse_stacks,
    find_stacks,
    get_stack,
    job_status,
    list_stacks,
    params_from,
    remove_from_stack,
    request_cancel,
    request_run,
    run_stacking,
    stack_membership,
    stacking_due,
)
from ingest.vocab import load_vocab
from storage.local import LocalStorage
from tests.factories import NOW, add_face, add_face_group, add_person, add_photo, add_upload
from tests.pages import Page, has_cyrillic, main, store_language, visible_text
from web.app import VOCAB_PATH, create_app
from web.deps import build_context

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
        conn,
        photo_id=photo_id,
        owner_id=owner_id,
        content_hash=f"qa-{owner_id}-{photo_id}",
        sources=sources or (f"Pictures/{photo_id}.jpg",),
        thumb_key=f"{photo_id}.jpg",
        shot_at=shot_at,
        embedding_model=EMBED_MODEL if vector is not None else None,
        **columns,
    )
    if vector is not None:
        write_vector(conn, photo_id, vector)
    return photo_id


def seed_stack(
    conn: sqlite3.Connection, *, cover_id: int, photo_ids: tuple[int, ...], owner_id: int = OWNER
) -> int:
    """A stored stack, as the stacking job leaves it (schema of design §6.3)."""
    stack_id = int(
        conn.execute(
            "INSERT INTO stacks(owner_id, cover_photo_id, created_at) VALUES (?, ?, ?)",
            (owner_id, cover_id, NOW),
        ).lastrowid
    )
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


_TILE_HREF = re.compile(r"/photo/\d+\?ctx=(?:library|stack)")


def grid_tiles(html: str) -> list[dict]:
    """Each library tile: its link, its thumbnail, and the text and tooltip of its marks:
    the stack mark, the near-duplicates mark and the ×N of duplicate files."""
    tiles = []
    for link in Page(html).find_all("a"):
        href = link.attrs.get("href", "")
        if not _TILE_HREF.match(href):
            continue
        marks = [e for e in link.descendants if e.tag == "span" and "title" in e.attrs]
        looks = [m for m in marks if m.text.startswith("⧉")]
        stack = looks.pop(0) if looks and stack_id_of(href) is not None else None
        dupe = next((m for m in marks if m.text.startswith("×")), None)
        images = [e.attrs.get("src") for e in link.descendants if e.tag == "img"]
        tiles.append(
            {
                "href": href,
                "img": images[0] if images else None,
                "stack_badge": stack.text if stack else None,
                "stack_title": stack.attrs["title"] if stack else None,
                "near_badge": looks[0].text if looks else None,
                "dupe_badge": dupe.text if dupe else None,
            }
        )
    return tiles


def stack_id_of(href: str) -> int | None:
    found = _STACK_CTX.search(href)
    return int(found.group(1)) if found else None


def tile_photo_id(tile: dict) -> int:
    found = re.search(r"/photo/(\d+)", tile["href"])
    assert found is not None, f"a tile links to no photo: {tile['href']!r}"
    return int(found.group(1))


PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)


START = datetime(2025, 7, 12, 10, 0, 0, tzinfo=UTC)


STACK_ID = 7


def _photo(photo_id: int, seconds: int, vector: list[float]) -> StackPhoto:
    return StackPhoto(photo_id=photo_id, shot_at=START + timedelta(seconds=seconds), vector=vector)


def _groups(photos: list[StackPhoto]) -> set[frozenset[int]]:
    return {frozenset(group) for group in find_stacks(photos, PARAMS)}


class TestFindStacks:
    """The pure grouping of look-alike shots and the one-tile-per-stack collapse."""

    def test_default_settings_give_the_planned_bounds(self, settings):
        assert params_from(settings) == PARAMS

    def test_look_alike_shots_seconds_apart_form_one_stack(self):
        photos = [
            _photo(1, 0, unit_vector(0)),
            _photo(2, 5, look_alike(0.97, 1)),
            _photo(3, 10, look_alike(0.97, 2)),
        ]

        assert _groups(photos) == {frozenset({1, 2, 3})}

    def test_a_gap_of_exactly_the_bound_still_stacks(self):
        photos = [_photo(1, 0, unit_vector(0)), _photo(2, 60, unit_vector(0))]

        assert _groups(photos) == {frozenset({1, 2})}

    def test_a_shot_one_second_past_the_gap_bound_stays_out(self):
        photos = [
            _photo(1, 0, unit_vector(0)),
            _photo(2, 5, unit_vector(0)),
            _photo(3, 66, unit_vector(0)),
        ]

        assert _groups(photos) == {frozenset({1, 2})}

    def test_a_shot_under_the_cosine_bound_stays_out(self):
        photos = [
            _photo(1, 0, unit_vector(0)),
            _photo(2, 5, unit_vector(0)),
            _photo(3, 7, look_alike(0.91, 3)),
        ]

        assert _groups(photos) == {frozenset({1, 2})}

    def test_collapse_puts_one_tile_per_stack_at_its_first_place_showing_the_cover(self):
        ref = StackRef(stack_id=STACK_ID, cover_id=2, size=3)
        membership = {1: ref, 2: ref, 3: ref}

        tiles = collapse_stacks([4, 3, 2, 1, 5], membership)

        assert tiles == [
            Tile(photo_id=4, stack=None),
            Tile(photo_id=2, stack=ref),
            Tile(photo_id=5, stack=None),
        ]

    def test_collapse_shows_the_first_listed_member_when_the_cover_is_filtered_out(self):
        ref = StackRef(stack_id=STACK_ID, cover_id=2, size=3)
        membership = {1: ref, 2: ref, 3: ref}

        tiles = collapse_stacks([4, 3, 1], membership)

        assert tiles == [Tile(photo_id=4, stack=None), Tile(photo_id=3, stack=ref)]


LATE_SECONDS = 600


def _burst(conn, photo_ids: tuple[int, ...] = (1, 2, 3), start: int = 0) -> None:
    """Look-alike shots 5 s apart: the first is the base vector, the others look-alikes."""
    for index, photo_id in enumerate(photo_ids):
        vector = unit_vector(0) if index == 0 else look_alike(0.97, photo_id)
        add_indexed_photo(conn, photo_id, vector=vector, shot_at=shot(start + 5 * index))


def _tag_quality(conn, photo_id: int, label: str, score: float) -> None:
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('quality', ?)", (label,))
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'quality' AND label = ?", (label,)
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, ?, 'pixel')",
        (photo_id, tag_id, score),
    )


def _stack_holding(conn, photo_id: int):
    return next((stack for stack in list_stacks(conn, OWNER) if photo_id in stack.photo_ids), None)


def _cancel_during_run(settings, conn) -> StackOutcome:
    """A run cancelled by the app while the worker reads the image vectors, after an earlier
    run stored the stack {1, 2} and the library then gained the look-alike photo 3."""
    _burst(conn, photo_ids=(1, 2))
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
    add_indexed_photo(conn, 3, vector=unit_vector(0), shot_at=shot(10))
    assert stacking_due(conn, OWNER, PARAMS)

    app_conn = connect(settings.db_path)
    cancelled: list[bool] = []

    def cancel_on_first_vector_read(statement: str) -> None:
        if cancelled or "photo_vec" not in statement:
            return
        if statement.lstrip().upper().startswith("SELECT"):
            cancelled.append(True)
            request_cancel(app_conn, OWNER)

    conn.set_trace_callback(cancel_on_first_vector_read)
    try:
        return run_stacking(conn, OWNER, PARAMS)
    finally:
        conn.set_trace_callback(None)
        app_conn.close()


UNLIKE_AXIS = 9
NEIGHBOUR_COSINE = 0.85


def _stack_if_due(conn) -> None:
    if stacking_due(conn, OWNER, PARAMS):
        run_stacking(conn, OWNER, PARAMS)


def _between(first: list[float], second: list[float]) -> list[float]:
    total = [a + b for a, b in zip(first, second, strict=True)]
    norm = math.sqrt(sum(value * value for value in total))
    return [value / norm for value in total]


class TestStackingRun:
    """The stacking job over stored photos, the owner's choices and the job's progress and Cancel."""

    def test_run_stacks_look_alike_shots_close_in_time_and_nothing_else(self, conn):
        _burst(conn)
        add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATE_SECONDS))
        add_indexed_photo(conn, 5, vector=unit_vector(0), shot_at=None)
        add_indexed_photo(conn, 6, vector=None, shot_at=shot(2))

        outcome = run_stacking(conn, OWNER, PARAMS)

        assert outcome == StackOutcome.DONE
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}
        assert set(stack_membership(conn, OWNER)) == {1, 2, 3}

    def test_another_owners_look_alike_photo_never_joins_the_stack(self, conn):
        _burst(conn)
        add_indexed_photo(conn, 7, vector=unit_vector(0), shot_at=shot(3), owner_id=OTHER_OWNER)

        run_stacking(conn, OWNER, PARAMS)

        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}
        assert list_stacks(conn, OTHER_OWNER) == []

    def test_a_drain_pass_after_indexing_stacks_the_look_alike_shots(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        context = build_context(settings)
        _burst(context.conn)

        drain_pass(context, load_vocab(VOCAB_PATH))

        assert stack_sets(list_stacks(context.conn, OWNER)) == {frozenset({1, 2, 3})}

    def test_the_sharpest_shot_is_the_automatic_cover(self, conn):
        _burst(conn)
        for photo_id, score in ((1, 0.3), (2, 0.9), (3, 0.5)):
            _tag_quality(conn, photo_id, "sharp", score)
        conn.execute("UPDATE photos SET width = 4000, height = 3000 WHERE id = 3")

        run_stacking(conn, OWNER, PARAMS)

        stack = _stack_holding(conn, 1)
        assert stack is not None
        assert (stack.cover_id, stack.photo_ids[0], stack.cover_chosen) == (2, 2, False)

    def test_a_stack_lists_its_cover_first_then_by_capture_time(self, conn):
        for photo_id, seconds in ((1, 0), (2, 5), (3, 10)):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(seconds))
        stack_id = seed_stack(conn, cover_id=3, photo_ids=(1, 2, 3))

        stack = get_stack(conn, OWNER, stack_id)

        assert stack is not None
        assert stack.photo_ids == (3, 1, 2)

    def test_a_chosen_cover_stays_the_cover_after_a_new_run(self, conn):
        _burst(conn)
        run_stacking(conn, OWNER, PARAMS)
        first = _stack_holding(conn, 1)
        assert first is not None
        chosen = next(photo_id for photo_id in first.photo_ids if photo_id != first.cover_id)
        choose_cover(conn, OWNER, chosen)

        request_run(conn, OWNER)
        outcome = run_stacking(conn, OWNER, PARAMS)

        stack = _stack_holding(conn, chosen)
        assert outcome == StackOutcome.DONE
        assert stack is not None
        assert (stack.cover_id, stack.cover_chosen) == (chosen, True)

    def test_a_removed_photo_stays_out_of_every_later_run(self, conn):
        _burst(conn)
        run_stacking(conn, OWNER, PARAMS)
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

        remove_from_stack(conn, OWNER, 3)
        request_run(conn, OWNER)
        run_stacking(conn, OWNER, PARAMS)

        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
        assert 3 not in stack_membership(conn, OWNER)

    def test_removing_a_photo_from_a_two_photo_stack_leaves_no_stack(self, conn):
        _burst(conn, photo_ids=(1, 2))
        run_stacking(conn, OWNER, PARAMS)
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

        remove_from_stack(conn, OWNER, 2)

        assert list_stacks(conn, OWNER) == []
        assert stack_membership(conn, OWNER) == {}

    def test_job_status_reports_the_running_stage_and_percent(self, conn):
        seed_running_job(conn, stage="Comparing photos", done=40, total=100)

        job = job_status(conn, OWNER)

        assert (job.state, job.stage, job.percent) == (StackState.RUNNING, "Comparing photos", 40)

    def test_cancel_keeps_the_stored_stacks_and_the_job_does_not_restart(self, settings, conn):
        outcome = _cancel_during_run(settings, conn)

        assert outcome == StackOutcome.CANCELLED
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
        assert job_status(conn, OWNER).state == StackState.CANCELLED
        assert not stacking_due(conn, OWNER, PARAMS)

    def test_a_library_change_after_a_cancel_makes_the_job_due_again(self, settings, conn):
        assert _cancel_during_run(settings, conn) == StackOutcome.CANCELLED

        add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(15))

        assert stacking_due(conn, OWNER, PARAMS)

    def test_find_stacks_again_after_a_cancel_makes_the_job_due_again(self, settings, conn):
        assert _cancel_during_run(settings, conn) == StackOutcome.CANCELLED

        request_run(conn, OWNER)

        assert stacking_due(conn, OWNER, PARAMS)

    def test_a_reindexed_vector_that_no_longer_looks_alike_leaves_the_stack(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        context = build_context(settings)
        vocab = load_vocab(VOCAB_PATH)
        _burst(context.conn)
        drain_pass(context, vocab)
        assert stack_sets(list_stacks(context.conn, OWNER)) == {frozenset({1, 2, 3})}

        write_vector(context.conn, 3, unit_vector(UNLIKE_AXIS))
        drain_pass(context, vocab)

        assert stack_sets(list_stacks(context.conn, OWNER)) == {frozenset({1, 2})}
        assert 3 not in stack_membership(context.conn, OWNER)

    def test_a_reindexed_vector_that_now_looks_alike_joins_the_stack(self, conn):
        _burst(conn, photo_ids=(1, 2))
        add_indexed_photo(conn, 3, vector=unit_vector(UNLIKE_AXIS), shot_at=shot(10))
        run_stacking(conn, OWNER, PARAMS)
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

        write_vector(conn, 3, look_alike(0.97, 3))
        _stack_if_due(conn)

        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

    def test_a_chosen_cover_stays_the_cover_when_a_reindexed_photo_joins_its_stack(self, conn):
        _burst(conn)
        add_indexed_photo(conn, 4, vector=unit_vector(UNLIKE_AXIS), shot_at=shot(15))
        run_stacking(conn, OWNER, PARAMS)
        choose_cover(conn, OWNER, 3)

        write_vector(conn, 4, look_alike(0.97, 4))
        _stack_if_due(conn)

        stack = _stack_holding(conn, 4)
        assert stack is not None
        assert set(stack.photo_ids) == {1, 2, 3, 4}
        assert (stack.cover_id, stack.cover_chosen) == (3, True)

    def test_two_stacks_merged_by_a_reindexed_photo_keep_the_latest_chosen_cover(self, conn):
        neighbour = look_alike(NEIGHBOUR_COSINE, 1)
        add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
        add_indexed_photo(conn, 2, vector=unit_vector(0), shot_at=shot(5))
        add_indexed_photo(conn, 3, vector=unit_vector(UNLIKE_AXIS), shot_at=shot(10))
        add_indexed_photo(conn, 4, vector=neighbour, shot_at=shot(15))
        add_indexed_photo(conn, 5, vector=neighbour, shot_at=shot(20))
        run_stacking(conn, OWNER, PARAMS)
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2}), frozenset({4, 5})}
        choose_cover(conn, OWNER, 1)
        choose_cover(conn, OWNER, 5)

        write_vector(conn, 3, _between(unit_vector(0), neighbour))
        _stack_if_due(conn)

        stack = _stack_holding(conn, 3)
        assert stack is not None
        assert set(stack.photo_ids) == {1, 2, 3, 4, 5}
        assert (stack.cover_id, stack.cover_chosen) == (5, True)


STACK_TABLES = {"stacks", "stack_photos", "stack_runs"}


STACK_COLUMNS = {"stack_choice", "stack_choice_at"}


RUN_DEADLINE_SECONDS = 10.0


POLL_SECONDS = 0.05


def _tables(conn) -> set[str]:
    return {
        row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def _photo_columns(conn) -> set[str]:
    return {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}


def _burst_stackupkeep(conn) -> None:
    for index, photo_id in enumerate((1, 2, 3)):
        vector = unit_vector(0) if index == 0 else look_alike(0.97, photo_id)
        add_indexed_photo(conn, photo_id, vector=vector, shot_at=shot(5 * index))


def _queued_run_over_a_changed_library(conn) -> None:
    """A stored stack {1, 2}, a new look-alike photo 3, and "Find stacks again" queued."""
    add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
    add_indexed_photo(conn, 2, vector=look_alike(0.97, 2), shot_at=shot(5))
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
    add_indexed_photo(conn, 3, vector=look_alike(0.97, 3), shot_at=shot(10))
    request_run(conn, OWNER)
    assert job_status(conn, OWNER).state == StackState.QUEUED


class TestStackUpkeep:
    """The stack schema migrates into an existing database, 'Find stacks again' queues or runs the job, and a folder delete drops a stack it left with one photo."""

    def test_migrating_a_database_from_before_stacks_twice_adds_them_and_keeps_the_photos(
        self, settings
    ):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        conn = connect(settings.db_path)
        migrate(conn)
        add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
        for table in ("stack_photos", "stacks", "stack_runs"):
            conn.execute(f"DROP TABLE {table}")
        for column in STACK_COLUMNS:
            conn.execute(f"ALTER TABLE photos DROP COLUMN {column}")
        assert not STACK_TABLES & _tables(conn)

        migrate(conn)
        migrate(conn)

        assert STACK_TABLES <= _tables(conn)
        assert STACK_COLUMNS <= _photo_columns(conn)
        assert conn.execute("SELECT id FROM photos").fetchall()[0]["id"] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        conn.close()

    def test_find_stacks_again_without_a_worker_runs_the_job_in_the_app(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.inline_drain = True
        app = create_app(settings)
        conn = app.state.context.conn
        _burst_stackupkeep(conn)

        with TestClient(app) as client:
            response = client.post("/stacks/run")
            deadline = time.monotonic() + RUN_DEADLINE_SECONDS
            while not list_stacks(conn, OWNER) and time.monotonic() < deadline:
                time.sleep(POLL_SECONDS)

        assert response.status_code == 200
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

    def test_find_stacks_again_with_a_worker_queues_the_job(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.inline_drain = False
        app = create_app(settings)
        conn = app.state.context.conn
        _burst_stackupkeep(conn)

        with TestClient(app) as client:
            response = client.post("/stacks/run")

        assert response.status_code == 200
        assert job_status(conn, OWNER).state == StackState.QUEUED
        assert list_stacks(conn, OWNER) == []

    def test_deleting_a_folder_drops_a_stack_it_leaves_with_one_photo(self, conn, tmp_path):
        trip, home = add_upload(conn, root_label="Trip"), add_upload(conn, root_label="Home")
        add_indexed_photo(
            conn, 1, vector=unit_vector(0), shot_at=shot(0), sources=("Trip/1.jpg",), upload_id=trip
        )
        for photo_id in (3, 4, 5):
            add_indexed_photo(
                conn,
                photo_id,
                vector=unit_vector(0),
                shot_at=shot(photo_id),
                sources=(f"Home/{photo_id}.jpg",),
                upload_id=home,
            )
        seed_stack(conn, cover_id=3, photo_ids=(1, 3))
        kept = seed_stack(conn, cover_id=4, photo_ids=(4, 5))

        enqueue_folder_deletion(conn, OWNER, "Trip")
        process_folder_deletions(
            conn,
            LocalStorage(tmp_path / "orig"),
            LocalStorage(tmp_path / "thumbs"),
            OWNER,
            320,
            1600,
        )

        assert [row["id"] for row in conn.execute("SELECT id FROM stacks")] == [kept]
        assert set(stack_membership(conn, OWNER)) == {4, 5}

    def test_cancel_of_a_queued_run_keeps_the_job_from_starting(self, conn):
        _queued_run_over_a_changed_library(conn)

        request_cancel(conn, OWNER)

        assert not stacking_due(conn, OWNER, PARAMS)
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

    def test_a_run_started_after_a_queued_cancel_keeps_the_stored_stacks(self, conn):
        _queued_run_over_a_changed_library(conn)
        assert stacking_due(conn, OWNER, PARAMS)

        request_cancel(conn, OWNER)
        outcome = run_stacking(conn, OWNER, PARAMS)

        assert outcome != StackOutcome.DONE
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}


GRID = "/library/page?offset=0"


HIDDEN_MEMBER = 9


def _hide(conn, member_id: int, main_id: int) -> None:
    conn.execute("UPDATE photos SET duplicate_of = ? WHERE id = ?", (main_id, member_id))


class TestStacksAndNearDuplicates:
    """Near-duplicate stacks together with main's near-duplicate groups (design §6.1, §6.3, §13): a hidden group member is never stacked, 'Remove from library' drops a stack it leaves with one photo, and a tile shows both badges."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as test_client:
            yield test_client

    def test_a_hidden_near_duplicate_member_is_never_stacked(self, conn):
        for photo_id in (1, 2, 3):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        _hide(conn, 2, 1)

        run_stacking(conn, OWNER, PARAMS)

        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 3})}

    def test_removing_a_photo_from_the_library_drops_a_stack_it_leaves_with_one_photo(
        self, conn, tmp_path
    ):
        for photo_id in (1, 2, 3, 4, 5):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        _hide(conn, 2, 1)
        seed_stack(conn, cover_id=3, photo_ids=(1, 3))
        kept = seed_stack(conn, cover_id=4, photo_ids=(4, 5))

        request_photo_removal(conn, OWNER, 1)
        process_photo_removals(
            conn,
            LocalStorage(tmp_path / "orig"),
            LocalStorage(tmp_path / "thumbs"),
            OWNER,
            320,
            1600,
        )

        assert [row["id"] for row in conn.execute("SELECT id FROM stacks")] == [kept]

    def test_a_stack_cover_with_hidden_near_duplicates_shows_both_badges(self, client):
        conn = client.app.state.context.conn
        for photo_id in (1, 2, 3, HIDDEN_MEMBER):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        _hide(conn, HIDDEN_MEMBER, 1)
        stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))

        html = client.get(GRID).text

        tiles = grid_tiles(html)
        assert [tile_photo_id(tile) for tile in tiles] == [1]
        assert stack_id_of(tiles[0]["href"]) == stack_id
        assert tiles[0]["stack_badge"] is not None and tiles[0]["stack_badge"].split() == ["⧉", "3"]
        assert [tile["near_badge"].split() for tile in tiles] == [["⧉", "1"]]


GONE_CARD = "This is no longer a stack."


LATER_BURST_SECONDS = 3600


def _two_bursts(conn) -> tuple[int, int]:
    """Bursts (1, 2, 3) and (11, 12, 13) an hour apart, stacked by a run; their stack ids."""
    for start, photo_ids in ((0, (1, 2, 3)), (LATER_BURST_SECONDS, (11, 12, 13))):
        for index, photo_id in enumerate(photo_ids):
            vector = unit_vector(0) if index == 0 else look_alike(0.97, photo_id)
            add_indexed_photo(conn, photo_id, vector=vector, shot_at=shot(start + 5 * index))
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
    membership = stack_membership(conn, OWNER)
    return membership[1].stack_id, membership[11].stack_id


def _rerun_after_removing_photo_3(client, conn, first_id: int) -> None:
    assert client.post(f"/stacks/{first_id}/remove", data={"photo_id": "3"}).status_code == 200
    assert stacking_due(conn, OWNER, PARAMS)
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE


def _vector_reads_while(conn, action) -> list[str]:
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        action()
    finally:
        conn.set_trace_callback(None)
    return [statement for statement in statements if "photo_vec" in statement]


def _reindexed_library(conn) -> None:
    for photo_id in (1, 2):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
    write_vector(conn, 2, look_alike(0.97, 2))


class TestStackActionsAfterRerun:
    """A stacking run renumbers the stacks, so a review card shown before the run posts an old stack id."""

    @pytest.fixture
    def app(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        return create_app(settings)

    @pytest.fixture
    def client(self, app):
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client

    @pytest.fixture
    def conn(self, app):
        return app.state.context.conn

    def test_an_old_card_acts_on_the_photos_current_stack_after_a_rerun(self, client, conn):
        first_id, second_id = _two_bursts(conn)
        _rerun_after_removing_photo_3(client, conn, first_id)
        current = stack_membership(conn, OWNER)[12]
        assert current.stack_id != second_id

        response = client.post(f"/stacks/{second_id}/cover", data={"photo_id": "12"})

        assert response.status_code == 200
        assert f"/stacks/{current.stack_id}/cover" in Page(response.text).targets()
        stack = get_stack(conn, OWNER, current.stack_id)
        assert stack is not None and (stack.cover_id, stack.cover_chosen) == (12, True)

    def test_an_old_card_for_a_photo_in_no_stack_answers_404_with_the_gone_card(self, client, conn):
        first_id, _ = _two_bursts(conn)
        _rerun_after_removing_photo_3(client, conn, first_id)

        response = client.post(f"/stacks/{first_id}/remove", data={"photo_id": "3"})

        assert response.status_code == 404
        assert GONE_CARD in visible_text(response.text)

    def test_a_run_that_replaces_the_stacks_during_an_action_answers_the_gone_card(
        self, client, conn, settings, monkeypatch
    ):
        first_id, _ = _two_bursts(conn)
        real_lookup = web.stacks_api.stack_of_photo

        def lookup_then_run_replaces_the_stacks(lookup_conn, owner_id, photo_id):
            found = real_lookup(lookup_conn, owner_id, photo_id)
            worker = connect(settings.db_path)
            try:
                worker.execute("DELETE FROM stacks WHERE owner_id = ?", (owner_id,))
            finally:
                worker.close()
            return found

        monkeypatch.setattr(web.stacks_api, "stack_of_photo", lookup_then_run_replaces_the_stacks)

        response = client.post(f"/stacks/{first_id}/cover", data={"photo_id": "2"})

        assert response.status_code == 404
        assert GONE_CARD in visible_text(response.text)
        assert list_stacks(conn, OWNER) == []

    def test_the_due_check_reads_no_image_vector(self, conn):
        _reindexed_library(conn)
        due: list[bool] = []

        reads = _vector_reads_while(conn, lambda: due.append(stacking_due(conn, OWNER, PARAMS)))

        assert due == [True]
        assert reads == []

    def test_cancel_reads_no_image_vector(self, conn):
        _reindexed_library(conn)
        request_run(conn, OWNER)

        reads = _vector_reads_while(conn, lambda: request_cancel(conn, OWNER))

        assert reads == []
        assert not stacking_due(conn, OWNER, PARAMS)

    def test_saving_stacks_reads_no_image_vector_while_it_holds_the_write_lock(self, conn):
        _reindexed_library(conn)
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        try:
            outcome = run_stacking(conn, OWNER, PARAMS)
        finally:
            conn.set_trace_callback(None)

        assert outcome == StackOutcome.DONE
        begin = statements.index("BEGIN IMMEDIATE")
        end = next(index for index in range(begin, len(statements))
                   if statements[index] in ("COMMIT", "ROLLBACK"))
        assert [s for s in statements[begin:end] if "photo_vec" in s] == []


SAVING_STAGE = "Saving stacks"


def _tag_sharp(conn, photo_id: int, score: float) -> None:
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('quality', 'sharp')")
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'quality' AND label = 'sharp'"
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, ?, 'pixel')",
        (photo_id, tag_id, score),
    )


def _two_owners(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
    for photo_id in (7, 8):
        add_indexed_photo(
            conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id), owner_id=OTHER_OWNER
        )
    other_stack = seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)
    return app, conn, other_stack


SETTLE_PASSES = 3


def _rerun_removing_during_comparison(settings, conn, photo_id: int) -> None:
    """A queued run during which the owner takes `photo_id` out of its stack from the app,
    while the worker reads the image vectors."""
    request_run(conn, OWNER)
    app_conn = connect(settings.db_path)
    removed: list[bool] = []

    def remove_on_first_vector_read(statement: str) -> None:
        if removed or "photo_vec" not in statement:
            return
        if statement.lstrip().upper().startswith("SELECT"):
            removed.append(True)
            remove_from_stack(app_conn, OWNER, photo_id)

    conn.set_trace_callback(remove_on_first_vector_read)
    try:
        run_stacking(conn, OWNER, PARAMS)
    finally:
        conn.set_trace_callback(None)
        app_conn.close()
    assert removed == [True]


class TestStackRegressions:
    """Regression tests of the stacks change beyond the acceptance tests: a cancel at the save step keeps the stored stacks, removing a cover keeps a valid cover, and another owner's stack never opens or changes."""

    def test_a_cancel_at_the_save_step_keeps_the_stored_stacks(self, settings, conn):
        for photo_id in (1, 2):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
        add_indexed_photo(conn, 3, vector=unit_vector(0), shot_at=shot(15))
        app_conn = connect(settings.db_path)
        cancelled: list[bool] = []

        def cancel_when_saving_starts(statement: str) -> None:
            if not cancelled and SAVING_STAGE in statement:
                cancelled.append(True)
                request_cancel(app_conn, OWNER)

        conn.set_trace_callback(cancel_when_saving_starts)
        try:
            outcome = run_stacking(conn, OWNER, PARAMS)
        finally:
            conn.set_trace_callback(None)
            app_conn.close()

        assert cancelled == [True]
        assert outcome == StackOutcome.CANCELLED
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

    def test_removing_the_cover_makes_the_sharpest_remaining_photo_the_cover(self, conn):
        for photo_id in (1, 2, 3):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        _tag_sharp(conn, 2, 0.2)
        _tag_sharp(conn, 3, 0.8)
        stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))

        remove_from_stack(conn, OWNER, 1)

        stack = get_stack(conn, OWNER, stack_id)
        assert stack is not None
        assert (stack.cover_id, stack.photo_ids) == (3, (3, 2))
        assert 1 not in stack_membership(conn, OWNER)

    def test_another_owners_stack_shows_none_of_its_photos_on_the_photo_page(self, settings):
        app, _, other_stack = _two_owners(settings)

        with TestClient(app) as client:
            body = client.get(f"/photo/1?ctx=stack:{other_stack}").text

        page = Page(body)
        for photo_id in (7, 8):
            assert f"/thumb/{photo_id}" not in page.images()
            assert not any(link.startswith(f"/photo/{photo_id}") for link in page.links())

    def test_a_stale_stack_link_opens_the_photo_as_a_library_leaf_without_a_collage(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        app = create_app(settings)
        conn = app.state.context.conn
        for photo_id in (1, 2, 3):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * photo_id))
        stale_stack = seed_stack(conn, cover_id=1, photo_ids=(1, 2))
        conn.execute("DELETE FROM stacks WHERE id = ?", (stale_stack,))

        with TestClient(app) as client:
            body = client.get(f"/photo/1?ctx=stack:{stale_stack}").text
            library_leaf = client.get("/photo/1?ctx=library").text

        assert "In Library" in visible_text(body)
        assert Page(library_leaf).collage_ids() == []
        assert Page(body).collage_ids() == []

    def test_remove_from_another_owners_stack_is_refused(self, settings):
        app, conn, other_stack = _two_owners(settings)

        with TestClient(app) as client:
            response = client.post(f"/stacks/{other_stack}/remove", data={"photo_id": "8"})

        assert response.status_code == 404
        assert (
            conn.execute("SELECT stack_choice FROM photos WHERE id = 8").fetchone()["stack_choice"]
            is None
        )
        other = get_stack(conn, OTHER_OWNER, other_stack)
        assert other is not None and other.photo_ids == (7, 8)

    def test_a_photo_removed_while_a_run_compares_stays_out_of_its_result(self, settings, conn):
        add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
        for photo_id in (2, 3):
            add_indexed_photo(conn, photo_id, vector=look_alike(0.97, photo_id),
                              shot_at=shot(5 * photo_id))
        assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

        _rerun_removing_during_comparison(settings, conn, 3)

        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
        assert 3 not in stack_membership(conn, OWNER)
        assert conn.execute(
            "SELECT stack_choice FROM photos WHERE id = 3"
        ).fetchone()["stack_choice"] == "removed"

    def test_a_bridge_photo_removed_while_a_run_compares_splits_the_burst(self, settings, conn):
        neighbour = look_alike(NEIGHBOUR_COSINE, 1)
        add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
        add_indexed_photo(conn, 2, vector=_between(unit_vector(0), neighbour), shot_at=shot(5))
        add_indexed_photo(conn, 3, vector=neighbour, shot_at=shot(10))
        assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
        assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

        _rerun_removing_during_comparison(settings, conn, 2)

        assert 2 not in stack_membership(conn, OWNER)
        for _ in range(SETTLE_PASSES):
            if not stacking_due(conn, OWNER, PARAMS):
                break
            run_stacking(conn, OWNER, PARAMS)
        assert list_stacks(conn, OWNER) == []
        assert conn.execute("SELECT count(*) AS n FROM photos").fetchone()["n"] == 3


PASSWORD = "pass8chr"


ALICE_LOGIN = "stacks_alice"


BOBBY_LOGIN = "stacks_bobby"


ALICE, BOBBY = 1, 2


ALICE_BURST, ALICE_PAIR, BOBBY_BURST = (1, 2, 3), (4, 5), (11, 12, 13)


PAIR_START_SECONDS = 3600


RUNNING_STAGE = "Comparing photos"


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert (
        client.post(
            "/signup", data={"login": login, "password": PASSWORD}, follow_redirects=False
        ).status_code
        == 303
    )
    return client


def _burst_stacksperaccount(
    conn, owner_id: int, photo_ids: tuple[int, ...], start: int = 0
) -> None:
    for index, photo_id in enumerate(photo_ids):
        add_indexed_photo(
            conn,
            photo_id,
            vector=unit_vector(0),
            shot_at=shot(start + 5 * index),
            owner_id=owner_id,
        )


def _thumbs(body: str, photo_ids: tuple[int, ...]) -> set[int]:
    shown = Page(body).images()
    return {photo_id for photo_id in photo_ids if f"/thumb/{photo_id}" in shown}


class TestStacksPerAccount:
    """Near-duplicate stacks belong to the logged-in account (design §3.2, §6.3): the library tiles, the stack count, the /stacks page, its actions and its job line, and the worker's stacking pass."""

    @pytest.fixture
    def app(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.require_login = True
        settings.inline_drain = False
        return create_app(settings)

    @pytest.fixture
    def accounts(self, app) -> dict:
        """Alice (account 1) has two stacks, Bobby (account 2) has one."""
        alice = _account(app, ALICE_LOGIN)
        bobby = _account(app, BOBBY_LOGIN)
        conn = app.state.context.conn
        _burst_stacksperaccount(conn, ALICE, ALICE_BURST)
        _burst_stacksperaccount(conn, ALICE, ALICE_PAIR, start=PAIR_START_SECONDS)
        _burst_stacksperaccount(conn, BOBBY, BOBBY_BURST)
        return {
            "alice": alice,
            "bobby": bobby,
            "conn": conn,
            "alice_burst": seed_stack(conn, cover_id=1, photo_ids=ALICE_BURST, owner_id=ALICE),
            "alice_pair": seed_stack(conn, cover_id=4, photo_ids=ALICE_PAIR, owner_id=ALICE),
            "bobby_burst": seed_stack(conn, cover_id=11, photo_ids=BOBBY_BURST, owner_id=BOBBY),
        }

    def test_each_accounts_library_collapses_its_own_stack_into_one_tile(self, accounts):
        tiles = grid_tiles(accounts["bobby"].get(GRID).text)

        assert [tile_photo_id(tile) for tile in tiles] == [11]
        assert stack_id_of(tiles[0]["href"]) == accounts["bobby_burst"]
        assert tiles[0]["stack_badge"] is not None and "3" in tiles[0]["stack_badge"]

    def test_the_stack_count_of_the_library_is_the_accounts_own(self, accounts):
        assert "Review stacks (2)" in visible_text(accounts["alice"].get("/library").text)
        assert "Review stacks (1)" in visible_text(accounts["bobby"].get("/library").text)

    def test_the_review_page_lists_only_the_accounts_own_stacks(self, accounts):
        every_photo = ALICE_BURST + ALICE_PAIR + BOBBY_BURST

        alice_page = accounts["alice"].get("/stacks")
        bobby_page = accounts["bobby"].get("/stacks")

        assert alice_page.status_code == 200 and bobby_page.status_code == 200
        assert _thumbs(alice_page.text, every_photo) == set(ALICE_BURST + ALICE_PAIR)
        assert _thumbs(bobby_page.text, every_photo) == set(BOBBY_BURST)

    def test_make_cover_in_another_accounts_stack_is_refused(self, accounts):
        response = accounts["bobby"].post(
            f"/stacks/{accounts['alice_burst']}/cover", data={"photo_id": "2"}
        )

        assert response.status_code == 404
        stack = get_stack(accounts["conn"], ALICE, accounts["alice_burst"])
        assert stack is not None and (stack.cover_id, stack.cover_chosen) == (1, False)

    def test_make_cover_in_the_accounts_own_stack_is_kept(self, accounts):
        response = accounts["bobby"].post(
            f"/stacks/{accounts['bobby_burst']}/cover", data={"photo_id": "13"}
        )

        assert response.status_code == 200
        stack = get_stack(accounts["conn"], BOBBY, accounts["bobby_burst"])
        assert stack is not None and (stack.cover_id, stack.cover_chosen) == (13, True)

    def test_remove_from_another_accounts_stack_is_refused(self, accounts):
        response = accounts["bobby"].post(
            f"/stacks/{accounts['alice_burst']}/remove", data={"photo_id": "3"}
        )

        assert response.status_code == 404
        assert stack_sets(list_stacks(accounts["conn"], ALICE)) == {
            frozenset(ALICE_BURST),
            frozenset(ALICE_PAIR),
        }

    def test_find_stacks_again_queues_a_run_for_the_requesting_account_only(self, accounts):
        response = accounts["bobby"].post("/stacks/run")

        assert response.status_code == 200
        requested = {
            row["owner_id"]
            for row in accounts["conn"].execute(
                "SELECT owner_id FROM stack_runs WHERE requested_at IS NOT NULL"
            )
        }
        assert requested == {BOBBY}

    def test_cancel_stops_the_requesting_accounts_job_only(self, accounts):
        seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=ALICE)
        seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=BOBBY)

        assert accounts["bobby"].post("/stacks/cancel").status_code == 200

        cancelled = {
            row["owner_id"]
            for row in accounts["conn"].execute(
                "SELECT owner_id FROM stack_runs WHERE cancel_requested_at IS NOT NULL"
            )
        }
        assert cancelled == {BOBBY}

    @pytest.mark.parametrize("page", ["/stacks", "/upload", "/stacks/job"])
    def test_the_job_line_shows_only_the_accounts_own_running_job(self, accounts, page):
        seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=ALICE)

        alice_body = accounts["alice"].get(page).text
        bobby_body = accounts["bobby"].get(page).text

        assert RUNNING_STAGE in visible_text(alice_body) and "40%" in visible_text(alice_body)
        assert RUNNING_STAGE not in visible_text(bobby_body)

    def test_a_drain_pass_stacks_every_accounts_photos_under_its_own_account(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        context = build_context(settings)
        _burst_stacksperaccount(context.conn, ALICE, ALICE_BURST)
        _burst_stacksperaccount(context.conn, BOBBY, BOBBY_BURST)

        drain_pass(context, load_vocab(VOCAB_PATH))

        assert stack_sets(list_stacks(context.conn, ALICE)) == {frozenset(ALICE_BURST)}
        assert stack_sets(list_stacks(context.conn, BOBBY)) == {frozenset(BOBBY_BURST)}

    def test_find_stacks_again_of_an_account_with_no_photos_ends_after_a_drain_pass(self, app):
        _account(app, ALICE_LOGIN)
        bobby = _account(app, BOBBY_LOGIN)
        conn = app.state.context.conn
        _burst_stacksperaccount(conn, ALICE, ALICE_BURST)
        assert bobby.post("/stacks/run").status_code == 200

        drain_pass(app.state.context, load_vocab(VOCAB_PATH))

        assert job_status(conn, BOBBY).state == StackState.IDLE
        assert "starting soon" not in visible_text(bobby.get("/stacks/job").text)


LATER_SECONDS = 3600


GONE_STACK_ID = 999


FACE_VECTOR = (1.0, 0.0, 0.0, 0.0)


BACK, PREVIOUS, NEXT = "Back", "Previous (←)", "Next (→)"


def _href(body: str, title: str) -> str | None:
    found = Page(body).titled_links(title)
    return found[0] if found else None


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


class TestStacksWithPersonFilter:
    """Main's library person filter together with the near-duplicate stack tiles, after the merge of main into the stacks branch (design §6.3, §9, §13.1)."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as test_client:
            yield test_client

    @pytest.fixture
    def library(self, client) -> dict[str, int]:
        """Photos 1–3 shot 5 s apart in one stack with cover 1, photo 4 an hour later on its own.
        Anna is in photos 2 and 4, not in the cover; Carl is in photo 4 only."""
        conn = client.app.state.context.conn
        for photo_id in (1, 2, 3):
            add_indexed_photo(
                conn, photo_id, vector=unit_vector(0), shot_at=shot(5 * (photo_id - 1))
            )
        add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATER_SECONDS))
        stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))
        anna = add_person(conn, name="Anna")
        carl = add_person(conn, name="Carl")
        for person_id, photo_ids in ((anna, (2, 4)), (carl, (4,))):
            group_id = add_face_group(conn, person_id=person_id)
            for photo_id in photo_ids:
                add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)
        return {"stack": stack_id, "anna": anna, "carl": carl}

    def test_a_person_filter_shows_the_stack_once_by_its_matching_member_with_the_full_count(
        self, client, library
    ):
        tiles = grid_tiles(client.get(f"{GRID}&person={library['anna']}").text)

        assert [tile_photo_id(tile) for tile in tiles] == [4, 2]
        stack_tile = tiles[1]
        assert stack_id_of(stack_tile["href"]) == library["stack"]
        assert stack_tile["stack_badge"] is not None and "3" in stack_tile["stack_badge"]
        assert _query(html.unescape(stack_tile["href"])).get("person") == [str(library["anna"])]

    def test_a_person_filter_that_matches_no_stack_member_shows_no_stack_tile(
        self, client, library
    ):
        tiles = grid_tiles(client.get(f"{GRID}&person={library['carl']}").text)

        assert [tile_photo_id(tile) for tile in tiles] == [4]
        assert stack_id_of(tiles[0]["href"]) is None

    def test_a_stack_opened_under_a_person_filter_pages_the_whole_stack_and_closes_to_the_filter(
        self, client, library
    ):
        anna = str(library["anna"])

        body = client.get(f"/photo/2?ctx=stack:{library['stack']}&person={anna}").text

        assert "2 / 3" in visible_text(body)
        previous, following = _href(body, PREVIOUS), _href(body, NEXT)
        assert previous is not None and following is not None
        for url, photo_id in ((previous, 1), (following, 3)):
            assert urlsplit(url).path == f"/photo/{photo_id}"
            assert _query(url).get("ctx") == [f"stack:{library['stack']}"]
            assert _query(url).get("person") == [anna]
        close = _href(body, BACK)
        assert close == f"/library?person={anna}"

    def test_a_gone_stack_link_under_a_person_filter_opens_the_person_filtered_library_leaf(
        self, client, library
    ):
        anna = str(library["anna"])

        body = client.get(f"/photo/2?ctx=stack:{GONE_STACK_ID}&person={anna}").text

        assert not any("ctx=stack" in target for target in Page(body).targets())
        assert _href(body, NEXT) is None
        previous = _href(body, PREVIOUS)
        assert previous is not None
        assert urlsplit(previous).path == "/photo/4"
        assert _query(previous).get("person") == [anna]
        assert _href(body, BACK) == f"/library?person={anna}"


FILTER = "date_from=2025-01-01"


_LATIN_WORD = re.compile(r"\b[A-Za-z]{3,}\b")
_POSITION = re.compile(r"\d+ / \d+")


def _library(conn, cover_id: int = 1, *, cover_sources: tuple[str, ...] | None = None) -> int:
    """Photos 1–3 shot 5 s apart in one stack, photo 4 an hour later on its own.
    The library shows them newest first: 4, 3, 2, 1."""
    for photo_id in (1, 2, 3):
        add_indexed_photo(
            conn,
            photo_id,
            vector=unit_vector(0),
            shot_at=shot(5 * (photo_id - 1)),
            sources=cover_sources if photo_id == cover_id else None,
        )
    add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATER_SECONDS))
    return seed_stack(conn, cover_id=cover_id, photo_ids=(1, 2, 3))


def _stack_tiles(html: str) -> list[dict]:
    return [tile for tile in grid_tiles(html) if stack_id_of(tile["href"]) is not None]


def _nav_target(body: str, direction: str) -> tuple[int, dict[str, list[str]]] | None:
    found = _href(body, PREVIOUS if direction == "prev" else NEXT)
    if found is None:
        return None
    url = urlsplit(found)
    return int(url.path.rsplit("/", 1)[-1]), parse_qs(url.query)


def _collage(body: str) -> list[int]:
    collage = Page(body).collage_ids()
    assert collage, "the photo page shows no collage of the stack"
    return collage


def _first_thumb_order(html: str, photo_ids: tuple[int, ...]) -> list[int]:
    shown = Page(html).images()
    missing = [photo_id for photo_id in photo_ids if f"/thumb/{photo_id}" not in shown]
    assert not missing, f"photos {missing} are not shown"
    return sorted(photo_ids, key=lambda photo_id: shown.index(f"/thumb/{photo_id}"))


class TestStackPages:
    """The stack tile of the library, the stack on the photo page, the review page with its owner actions, and the stacking job line."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as test_client:
            yield test_client

    @pytest.fixture
    def conn(self, client):
        return client.app.state.context.conn

    def test_the_library_shows_one_tile_per_stack_with_its_size(self, client, conn):
        stack_id = _library(conn)

        tiles = grid_tiles(client.get(GRID).text)

        assert [tile_photo_id(tile) for tile in tiles] == [4, 1]
        stack_tile = tiles[1]
        assert stack_id_of(stack_tile["href"]) == stack_id
        assert stack_tile["img"] == "/thumb/1"
        assert stack_tile["stack_badge"] is not None and "3" in stack_tile["stack_badge"]
        assert stack_id_of(tiles[0]["href"]) is None

    def test_a_filter_that_hides_the_cover_shows_a_matching_member_with_the_full_count(
        self, client, conn
    ):
        for photo_id in (1, 2, 3):
            sources = ("Pictures/2.jpg", "Desktop/2 copy.jpg") if photo_id == 2 else None
            add_indexed_photo(
                conn,
                photo_id,
                vector=unit_vector(0),
                shot_at=shot(5 * (photo_id - 1)),
                sources=sources,
            )
        stack_id = seed_stack(conn, cover_id=1, photo_ids=(1, 2, 3))

        tiles = grid_tiles(client.get(f"{GRID}&dupes=1").text)

        assert [tile_photo_id(tile) for tile in tiles] == [2]
        assert stack_id_of(tiles[0]["href"]) == stack_id
        assert tiles[0]["stack_badge"] is not None and "3" in tiles[0]["stack_badge"]

    def test_a_stack_tile_opens_the_whole_stack_and_closes_to_the_filtered_library(
        self, client, conn
    ):
        stack_id = _library(conn, cover_id=2)

        body = client.get(f"/photo/2?ctx=stack:{stack_id}&{FILTER}").text

        collage = _collage(body)
        assert set(collage) == {1, 2, 3}
        assert "1 / 3" in visible_text(body)
        assert _href(body, PREVIOUS) is None
        next_target = _nav_target(body, "next")
        assert next_target is not None
        assert next_target[0] == 1
        assert next_target[1].get("ctx") == [f"stack:{stack_id}"]
        assert _href(body, BACK) == "/library?date_from=2025-01-01"

    def test_the_last_photo_of_a_stack_pages_back_within_the_stack_only(self, client, conn):
        stack_id = _library(conn, cover_id=2)

        body = client.get(f"/photo/3?ctx=stack:{stack_id}").text

        assert "3 / 3" in visible_text(body)
        assert _href(body, NEXT) is None
        prev_target = _nav_target(body, "prev")
        assert prev_target is not None
        assert prev_target[0] == 1
        assert prev_target[1].get("ctx") == [f"stack:{stack_id}"]

    def test_the_review_page_lists_every_stack_of_the_owner_with_its_cover_first(
        self, client, conn
    ):
        _library(conn, cover_id=2)
        for photo_id, seconds in ((5, 7200), (6, 7205)):
            add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(seconds))
        seed_stack(conn, cover_id=6, photo_ids=(5, 6))
        for photo_id in (7, 8):
            add_indexed_photo(
                conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id), owner_id=OTHER_OWNER
            )
        seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)

        response = client.get("/stacks")

        assert response.status_code == 200
        page = main(response.text)
        assert _first_thumb_order(page, (1, 2, 3)) == [2, 1, 3]
        assert _first_thumb_order(page, (5, 6)) == [6, 5]
        shown = Page(page).images()
        for photo_id in (4, 7, 8):
            assert f"/thumb/{photo_id}" not in shown

    def test_make_cover_marks_the_photo_and_the_library_tile_shows_it(self, client, conn):
        stack_id = _library(conn, cover_id=1)

        response = client.post(f"/stacks/{stack_id}/cover", data={"photo_id": "3"})

        assert response.status_code == 200
        assert _first_thumb_order(response.text, (1, 2, 3))[0] == 3
        stack = get_stack(conn, OWNER, stack_id)
        assert stack is not None and (stack.cover_id, stack.cover_chosen) == (3, True)
        stack_tiles = _stack_tiles(client.get(GRID).text)
        assert [tile["img"] for tile in stack_tiles] == ["/thumb/3"]

    def test_make_cover_of_a_photo_in_no_stack_is_refused(self, client, conn):
        stack_id = _library(conn)

        response = client.post(f"/stacks/{stack_id}/cover", data={"photo_id": "4"})

        assert response.status_code == 404

    def test_make_cover_in_another_owners_stack_is_refused(self, client, conn):
        for photo_id in (7, 8):
            add_indexed_photo(
                conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id), owner_id=OTHER_OWNER
            )
        other_stack = seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)

        response = client.post(f"/stacks/{other_stack}/cover", data={"photo_id": "8"})

        assert response.status_code == 404
        assert (
            conn.execute(
                "SELECT cover_photo_id FROM stacks WHERE id = ?", (other_stack,)
            ).fetchone()["cover_photo_id"]
            == 7
        )

    def test_remove_from_stack_gives_the_photo_its_own_tile_again(self, client, conn):
        stack_id = _library(conn, cover_id=1)

        response = client.post(f"/stacks/{stack_id}/remove", data={"photo_id": "3"})

        assert response.status_code == 200
        tiles = grid_tiles(client.get(GRID).text)
        assert [tile_photo_id(tile) for tile in tiles] == [4, 3, 1]
        assert stack_id_of(tiles[1]["href"]) is None
        assert tiles[2]["stack_badge"] is not None and "2" in tiles[2]["stack_badge"]

    def test_remove_of_a_photo_in_no_stack_is_refused(self, client, conn):
        stack_id = _library(conn)

        response = client.post(f"/stacks/{stack_id}/remove", data={"photo_id": "4"})

        assert response.status_code == 404

    def test_an_exact_duplicate_that_covers_a_stack_shows_both_badges(self, client, conn):
        _library(conn, cover_id=1, cover_sources=("Pictures/1.jpg", "Desktop/1 copy.jpg"))

        stack_tiles = _stack_tiles(client.get(GRID).text)

        assert len(stack_tiles) == 1
        assert stack_tiles[0]["dupe_badge"] is not None and "×2" in stack_tiles[0]["dupe_badge"]
        assert stack_tiles[0]["stack_badge"] is not None and "3" in stack_tiles[0]["stack_badge"]
        assert (
            conn.execute(
                "SELECT count(*) AS n FROM photos WHERE content_hash = 'qa-1-1'"
            ).fetchone()["n"]
            == 1
        )

    def test_the_job_line_shows_the_stage_the_percent_and_cancel(self, client, conn):
        seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

        body = client.get("/stacks/job").text

        assert RUNNING_STAGE in visible_text(body)
        assert "40%" in visible_text(body)
        assert "/stacks/cancel" in Page(body).targets()

    @pytest.mark.parametrize("page", ["/stacks", "/upload"])
    def test_the_review_and_upload_pages_show_the_running_job(self, client, conn, page):
        seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

        body = client.get(page).text

        assert RUNNING_STAGE in visible_text(body)
        assert "40%" in visible_text(body)

    def test_cancel_asks_the_running_job_to_stop(self, client, conn):
        seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)

        response = client.post("/stacks/cancel")

        assert response.status_code == 200
        assert (
            conn.execute(
                "SELECT cancel_requested_at FROM stack_runs WHERE owner_id = ?", (OWNER,)
            ).fetchone()["cancel_requested_at"]
            is not None
        )

    def test_the_review_page_in_russian_has_no_english_text(self, client, conn):
        _library(conn)
        seed_running_job(conn, stage=RUNNING_STAGE, done=40, total=100)
        store_language(client, "ru")

        for text in (
            visible_text(main(client.get("/stacks").text)),
            visible_text(client.get("/stacks/job").text),
        ):
            assert has_cyrillic(text), text
            assert _LATIN_WORD.findall(text) == [], text

    def test_the_stack_tile_and_the_stack_photo_page_in_russian(self, client, conn):
        stack_id = _library(conn)
        store_language(client, "ru")

        stack_tiles = _stack_tiles(client.get(GRID).text)
        body = client.get(f"/photo/1?ctx=stack:{stack_id}").text

        assert len(stack_tiles) == 1
        assert has_cyrillic(stack_tiles[0]["stack_title"] or "")
        _collage(body)
        heading = min(
            (e.text for e in Page(body).find_all("div") if _POSITION.search(e.text)), key=len
        )
        assert _LATIN_WORD.findall(heading) == [], heading

    def test_a_stack_photo_opened_from_the_review_page_closes_to_it(self, client, conn):
        stack_id = _library(conn, cover_id=2)

        body = client.get(f"/photo/2?ctx=stack:{stack_id}&stack_origin=review").text

        assert _href(body, BACK) == "/stacks"
        next_target = _nav_target(body, "next")
        assert next_target is not None
        assert next_target[1].get("stack_origin") == ["review"]

    def test_an_old_stack_link_to_a_member_keeps_the_filtered_library_order(self, client, conn):
        stack_id = _library(conn, cover_id=1)

        body = client.get(f"/photo/3?ctx=stack:{stack_id + 1}&{FILTER}").text

        assert Page(body).collage_ids() == []
        assert "2 / 2" in visible_text(body)
        prev_target = _nav_target(body, "prev")
        assert prev_target is not None
        assert prev_target[0] == 4
        assert _href(body, BACK) == "/library?date_from=2025-01-01"

    def test_a_stack_origin_other_than_review_is_never_a_close_target(self, client, conn):
        stack_id = _library(conn, cover_id=2)

        body = client.get(
            f"/photo/2?ctx=stack:{stack_id}&stack_origin=https://example.invalid/stacks"
        ).text

        assert _href(body, BACK) == "/library"
        assert "example.invalid" not in body
        next_target = _nav_target(body, "next")
        assert next_target is not None
        assert "stack_origin" not in next_target[1]


GONE_ALBUM_CTX = "album:memories::memory-9"


GONE_CHAT_MEMORY_CTX = "chat-memory:memory-9"


class TestGoneCollectionContext:
    """A photo link whose memory no longer exists (a memories rebuild renamed it) opens the photo as a plain library leaf, like a gone stack does: no collage of the whole library and no dead ctx carried on its links (design §13, §13.1)."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        app = create_app(settings)
        conn = app.state.context.conn
        for photo_id in (1, 2, 3, 4):
            add_photo(
                conn,
                photo_id=photo_id,
                content_hash=f"h{photo_id}",
                thumb_key=f"{photo_id}.jpg",
                caption="x",
                shot_at=f"2025-07-1{photo_id}T10:00:00",
            )
        replace_memories(
            conn, 1, [Memory("Beach day", "An afternoon by the water.", [1, 2], "sig")]
        )
        with TestClient(app) as test_client:
            yield test_client

    @pytest.mark.parametrize("gone_ctx", [GONE_ALBUM_CTX, GONE_CHAT_MEMORY_CTX])
    def test_a_gone_memory_link_opens_the_photo_as_a_library_leaf_without_a_collage(
        self, client, gone_ctx
    ):
        body = client.get("/photo/2", params={"ctx": gone_ctx}).text

        assert "In Library" in visible_text(body)
        assert Page(body).collage_ids() == []

    @pytest.mark.parametrize("gone_ctx", [GONE_ALBUM_CTX, GONE_CHAT_MEMORY_CTX])
    def test_a_gone_memory_link_does_not_carry_its_dead_ctx_on_the_photo_links(
        self, client, gone_ctx
    ):
        body = client.get("/photo/2", params={"ctx": gone_ctx}).text
        encoded = gone_ctx.replace(":", "%3A")

        targets = Page(body).targets()
        assert not any(f"ctx={encoded}" in t or f"ctx={gone_ctx}" in t for t in targets)


GONE_ORIGIN_ID = 999


def _close_href(body: str) -> str:
    return Page(body).titled_links("Back")[0]


class TestGoneContextFallback:
    """Every photo link whose ctx names no live collection — a gone 'similar' origin, an unknown ctx, a rebuilt memory — opens a plain library leaf that keeps the library's filters on close and leaves the similar strip whole (design §13.1)."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.similar_score_min = 0.0
        app = create_app(settings)
        conn = app.state.context.conn
        for photo_id in (1, 2, 3, 4):
            add_photo(
                conn,
                photo_id=photo_id,
                content_hash=f"h{photo_id}",
                thumb_key=f"{photo_id}.jpg",
                caption="x",
                shot_at=f"2025-07-1{photo_id}T10:00:00",
            )
        with TestClient(app) as test_client:
            yield test_client

    def test_a_link_from_a_gone_similar_origin_closes_to_the_filtered_library(self, client):
        body = client.get(f"/photo/2?ctx=similar:{GONE_ORIGIN_ID}&{FILTER}").text

        assert "In Library" in visible_text(body)
        assert _close_href(body) == f"/library?{FILTER}"
        assert not any("ctx=similar" in target for target in Page(body).targets())

    def test_an_unknown_ctx_opens_a_library_leaf_that_does_not_carry_it(self, client):
        body = client.get("/photo/2?ctx=bogus").text

        assert "In Library" in visible_text(body)
        assert Page(body).collage_ids() == []
        assert not any("ctx=bogus" in target for target in Page(body).targets())
        assert _close_href(body) == "/library"

    def test_a_gone_memory_link_leaves_the_similar_strip_whole(self, client):
        conn = client.app.state.context.conn
        write_vector(conn, 1, FakeEmbedder().embed_texts(["dog"])[0])
        conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('subject', 'dog')")
        tag_id = conn.execute(
            "SELECT id FROM tags WHERE dimension = 'subject' AND label = 'dog'"
        ).fetchone()["id"]
        for photo_id in (1, 2, 4):
            conn.execute(
                "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 1.0, 'siglip')",
                (photo_id, tag_id),
            )
        replace_memories(conn, 1, [Memory("Beach day", "desc", [1, 2], "sig")])

        body = client.get("/photo/1/similar?ctx=album:memories::memory-9").text

        links = Page(body).links()
        assert "/photo/2?ctx=similar:1" in links
        assert "/photo/4?ctx=similar:1" in links

    @pytest.mark.parametrize("kind", ["stack", "similar", "duplicates"])
    def test_a_ctx_id_past_the_sqlite_integer_range_falls_back_like_an_unknown_id(self, client, kind):
        # An id past SQLite's 64-bit integer raised OverflowError, so the photo page answered 500.
        lenient = TestClient(client.app, raise_server_exceptions=False)

        for huge_id in ("9" * 40, str(2**63)):
            response = lenient.get(f"/photo/2?ctx={kind}:{huge_id}&{FILTER}")

            assert response.status_code == 200, (huge_id, response.status_code)
            assert "In Library" in visible_text(response.text), huge_id
            assert _close_href(response.text) == f"/library?{FILTER}", huge_id
            assert not any(f"ctx={kind}" in t for t in Page(response.text).targets()), huge_id
