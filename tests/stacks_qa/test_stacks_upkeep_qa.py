"""Regression tests (TECH-64 review R1, F7): the stack schema migrates into an existing
database, "Find stacks again" queues or runs the job, and a folder delete drops a stack it
left with one photo."""

import time

from fastapi.testclient import TestClient

from db.connection import connect, migrate
from ingest.folders import enqueue_folder_deletion, process_folder_deletions
from ingest.stacks import (
    StackOutcome,
    StackParams,
    StackState,
    job_status,
    list_stacks,
    request_cancel,
    request_run,
    run_stacking,
    stack_membership,
    stacking_due,
)
from storage.local import LocalStorage
from tests.factories import add_upload
from tests.stacks_qa.support import (
    OWNER,
    add_indexed_photo,
    look_alike,
    seed_stack,
    shot,
    stack_sets,
    unit_vector,
)
from web.app import create_app

STACK_TABLES = {"stacks", "stack_photos", "stack_runs"}
STACK_COLUMNS = {"stack_choice", "stack_choice_at"}
RUN_DEADLINE_SECONDS = 10.0
POLL_SECONDS = 0.05
PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)


def _tables(conn) -> set[str]:
    return {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _photo_columns(conn) -> set[str]:
    return {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}


def test_migrating_a_database_from_before_stacks_twice_adds_them_and_keeps_the_photos(settings):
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


def _burst(conn) -> None:
    for index, photo_id in enumerate((1, 2, 3)):
        vector = unit_vector(0) if index == 0 else look_alike(0.97, photo_id)
        add_indexed_photo(conn, photo_id, vector=vector, shot_at=shot(5 * index))


def test_find_stacks_again_without_a_worker_runs_the_job_in_the_app(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.inline_drain = True
    app = create_app(settings)
    conn = app.state.context.conn
    _burst(conn)

    with TestClient(app) as client:
        response = client.post("/stacks/run")
        deadline = time.monotonic() + RUN_DEADLINE_SECONDS
        while not list_stacks(conn, OWNER) and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)

    assert response.status_code == 200
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}


def test_find_stacks_again_with_a_worker_queues_the_job(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.inline_drain = False
    app = create_app(settings)
    conn = app.state.context.conn
    _burst(conn)

    with TestClient(app) as client:
        response = client.post("/stacks/run")

    assert response.status_code == 200
    assert job_status(conn, OWNER).state == StackState.QUEUED
    assert list_stacks(conn, OWNER) == []


def test_deleting_a_folder_drops_a_stack_it_leaves_with_one_photo(conn, tmp_path):
    trip, home = add_upload(conn, root_label="Trip"), add_upload(conn, root_label="Home")
    add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0),
                      sources=("Trip/1.jpg",), upload_id=trip)
    for photo_id in (3, 4, 5):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id),
                          sources=(f"Home/{photo_id}.jpg",), upload_id=home)
    seed_stack(conn, cover_id=3, photo_ids=(1, 3))
    kept = seed_stack(conn, cover_id=4, photo_ids=(4, 5))

    enqueue_folder_deletion(conn, OWNER, "Trip")
    process_folder_deletions(conn, LocalStorage(tmp_path / "orig"),
                             LocalStorage(tmp_path / "thumbs"), OWNER, 320, 1600)

    assert [row["id"] for row in conn.execute("SELECT id FROM stacks")] == [kept]
    assert set(stack_membership(conn, OWNER)) == {4, 5}


def _queued_run_over_a_changed_library(conn) -> None:
    """A stored stack {1, 2}, a new look-alike photo 3, and "Find stacks again" queued."""
    add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
    add_indexed_photo(conn, 2, vector=look_alike(0.97, 2), shot_at=shot(5))
    assert run_stacking(conn, OWNER, PARAMS) == StackOutcome.DONE
    add_indexed_photo(conn, 3, vector=look_alike(0.97, 3), shot_at=shot(10))
    request_run(conn, OWNER)
    assert job_status(conn, OWNER).state == StackState.QUEUED


def test_cancel_of_a_queued_run_keeps_the_job_from_starting(conn):
    _queued_run_over_a_changed_library(conn)

    request_cancel(conn, OWNER)

    assert not stacking_due(conn, OWNER, PARAMS)
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}


def test_a_run_started_after_a_queued_cancel_keeps_the_stored_stacks(conn):
    _queued_run_over_a_changed_library(conn)
    assert stacking_due(conn, OWNER, PARAMS)

    request_cancel(conn, OWNER)
    outcome = run_stacking(conn, OWNER, PARAMS)

    assert outcome != StackOutcome.DONE
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
