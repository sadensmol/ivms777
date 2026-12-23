"""Regression tests of the stacks change (TECH-64) beyond the acceptance tests: a cancel at
the save step keeps the stored stacks, removing a cover keeps a valid cover, and another
owner's stack never opens or changes."""

import math

from fastapi.testclient import TestClient

from db.connection import connect
from embedding.store import write_vector
from ingest.stacks import (
    StackOutcome,
    StackParams,
    get_stack,
    list_stacks,
    remove_from_stack,
    request_cancel,
    request_run,
    run_stacking,
    stack_membership,
    stacking_due,
)
from tests.stacks_qa.support import (
    OTHER_OWNER,
    OWNER,
    add_indexed_photo,
    look_alike,
    seed_stack,
    shot,
    stack_sets,
    unit_vector,
)
from web.app import create_app

PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)
SAVING_STAGE = "Saving stacks"
NEIGHBOUR_COSINE = 0.85
SETTLE_PASSES = 3


def _tag_sharp(conn, photo_id: int, score: float) -> None:
    conn.execute("INSERT OR IGNORE INTO tags(dimension, label) VALUES ('quality', 'sharp')")
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'quality' AND label = 'sharp'"
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, ?, 'pixel')",
        (photo_id, tag_id, score),
    )


def test_a_cancel_at_the_save_step_keeps_the_stored_stacks(settings, conn):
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


def test_removing_the_cover_makes_the_sharpest_remaining_photo_the_cover(conn):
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


def _two_owners(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_indexed_photo(conn, 1, vector=unit_vector(0), shot_at=shot(0))
    for photo_id in (7, 8):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(photo_id),
                          owner_id=OTHER_OWNER)
    other_stack = seed_stack(conn, cover_id=7, photo_ids=(7, 8), owner_id=OTHER_OWNER)
    return app, conn, other_stack


def test_another_owners_stack_shows_none_of_its_photos_on_the_photo_page(settings):
    app, _, other_stack = _two_owners(settings)

    with TestClient(app) as client:
        body = client.get(f"/photo/1?ctx=stack:{other_stack}").text

    for photo_id in (7, 8):
        assert f'src="/thumb/{photo_id}"' not in body
        assert f'href="/photo/{photo_id}' not in body


def test_a_stale_stack_link_opens_the_photo_as_a_library_leaf_without_a_collage(settings):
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

    assert "In</span> <strong>Library</strong>" in body
    assert 'class="collection-collage"' not in library_leaf
    assert 'class="collection-collage"' not in body


def test_remove_from_another_owners_stack_is_refused(settings):
    app, conn, other_stack = _two_owners(settings)

    with TestClient(app) as client:
        response = client.post(f"/stacks/{other_stack}/remove", data={"photo_id": "8"})

    assert response.status_code == 404
    assert conn.execute(
        "SELECT stack_choice FROM photos WHERE id = 8"
    ).fetchone()["stack_choice"] is None
    other = get_stack(conn, OTHER_OWNER, other_stack)
    assert other is not None and other.photo_ids == (7, 8)


def _between(first: list[float], second: list[float]) -> list[float]:
    total = [a + b for a, b in zip(first, second, strict=True)]
    norm = math.sqrt(sum(value * value for value in total))
    return [value / norm for value in total]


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


def test_a_photo_removed_while_a_run_compares_stays_out_of_its_result(settings, conn):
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


def test_a_bridge_photo_removed_while_a_run_compares_splits_the_burst(settings, conn):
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


def test_the_due_check_reads_no_image_vector(conn):
    _reindexed_library(conn)
    due: list[bool] = []

    reads = _vector_reads_while(conn, lambda: due.append(stacking_due(conn, OWNER, PARAMS)))

    assert due == [True]
    assert reads == []


def test_cancel_reads_no_image_vector(conn):
    _reindexed_library(conn)
    request_run(conn, OWNER)

    reads = _vector_reads_while(conn, lambda: request_cancel(conn, OWNER))

    assert reads == []
    assert not stacking_due(conn, OWNER, PARAMS)


def test_saving_stacks_reads_no_image_vector_while_it_holds_the_write_lock(conn):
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
