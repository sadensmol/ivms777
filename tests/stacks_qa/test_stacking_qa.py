"""AC1, AC4, AC6, AC7, AC9, AC10: the stacking job over stored photos, the owner's choices
and the job's progress and Cancel."""

import math

from db.connection import connect
from embedding.store import write_vector
from ingest.pipeline import drain_pass
from ingest.stacks import (
    StackOutcome,
    StackParams,
    StackState,
    choose_cover,
    get_stack,
    job_status,
    list_stacks,
    remove_from_stack,
    request_cancel,
    request_run,
    run_stacking,
    stack_membership,
    stacking_due,
)
from ingest.vocab import load_vocab
from tests.stacks_qa.support import (
    OTHER_OWNER,
    OWNER,
    add_indexed_photo,
    look_alike,
    seed_running_job,
    seed_stack,
    shot,
    stack_sets,
    unit_vector,
)
from web.app import VOCAB_PATH
from web.deps import build_context

PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)
LATE_SECONDS = 600
UNLIKE_AXIS = 9
NEIGHBOUR_COSINE = 0.85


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
    return next((stack for stack in list_stacks(conn, OWNER) if photo_id in stack.photo_ids),
                None)


def test_run_stacks_look_alike_shots_close_in_time_and_nothing_else(conn):
    _burst(conn)
    add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(LATE_SECONDS))
    add_indexed_photo(conn, 5, vector=unit_vector(0), shot_at=None)
    add_indexed_photo(conn, 6, vector=None, shot_at=shot(2))

    outcome = run_stacking(conn, OWNER, PARAMS)

    assert outcome == StackOutcome.DONE
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}
    assert set(stack_membership(conn, OWNER)) == {1, 2, 3}


def test_another_owners_look_alike_photo_never_joins_the_stack(conn):
    _burst(conn)
    add_indexed_photo(conn, 7, vector=unit_vector(0), shot_at=shot(3), owner_id=OTHER_OWNER)

    run_stacking(conn, OWNER, PARAMS)

    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}
    assert list_stacks(conn, OTHER_OWNER) == []


def test_a_drain_pass_after_indexing_stacks_the_look_alike_shots(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    context = build_context(settings)
    _burst(context.conn)

    drain_pass(context, load_vocab(VOCAB_PATH))

    assert stack_sets(list_stacks(context.conn, OWNER)) == {frozenset({1, 2, 3})}


def test_the_sharpest_shot_is_the_automatic_cover(conn):
    _burst(conn)
    for photo_id, score in ((1, 0.3), (2, 0.9), (3, 0.5)):
        _tag_quality(conn, photo_id, "sharp", score)
    conn.execute("UPDATE photos SET width = 4000, height = 3000 WHERE id = 3")

    run_stacking(conn, OWNER, PARAMS)

    stack = _stack_holding(conn, 1)
    assert stack is not None
    assert (stack.cover_id, stack.photo_ids[0], stack.cover_chosen) == (2, 2, False)


def test_a_stack_lists_its_cover_first_then_by_capture_time(conn):
    for photo_id, seconds in ((1, 0), (2, 5), (3, 10)):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0), shot_at=shot(seconds))
    stack_id = seed_stack(conn, cover_id=3, photo_ids=(1, 2, 3))

    stack = get_stack(conn, OWNER, stack_id)

    assert stack is not None
    assert stack.photo_ids == (3, 1, 2)


def test_a_chosen_cover_stays_the_cover_after_a_new_run(conn):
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


def test_a_removed_photo_stays_out_of_every_later_run(conn):
    _burst(conn)
    run_stacking(conn, OWNER, PARAMS)
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}

    remove_from_stack(conn, OWNER, 3)
    request_run(conn, OWNER)
    run_stacking(conn, OWNER, PARAMS)

    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
    assert 3 not in stack_membership(conn, OWNER)


def test_removing_a_photo_from_a_two_photo_stack_leaves_no_stack(conn):
    _burst(conn, photo_ids=(1, 2))
    run_stacking(conn, OWNER, PARAMS)
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

    remove_from_stack(conn, OWNER, 2)

    assert list_stacks(conn, OWNER) == []
    assert stack_membership(conn, OWNER) == {}


def test_job_status_reports_the_running_stage_and_percent(conn):
    seed_running_job(conn, stage="Comparing photos", done=40, total=100)

    job = job_status(conn, OWNER)

    assert (job.state, job.stage, job.percent) == (StackState.RUNNING, "Comparing photos", 40)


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


def test_cancel_keeps_the_stored_stacks_and_the_job_does_not_restart(settings, conn):
    outcome = _cancel_during_run(settings, conn)

    assert outcome == StackOutcome.CANCELLED
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}
    assert job_status(conn, OWNER).state == StackState.CANCELLED
    assert not stacking_due(conn, OWNER, PARAMS)


def test_a_library_change_after_a_cancel_makes_the_job_due_again(settings, conn):
    assert _cancel_during_run(settings, conn) == StackOutcome.CANCELLED

    add_indexed_photo(conn, 4, vector=unit_vector(0), shot_at=shot(15))

    assert stacking_due(conn, OWNER, PARAMS)


def test_find_stacks_again_after_a_cancel_makes_the_job_due_again(settings, conn):
    assert _cancel_during_run(settings, conn) == StackOutcome.CANCELLED

    request_run(conn, OWNER)

    assert stacking_due(conn, OWNER, PARAMS)


def _stack_if_due(conn) -> None:
    if stacking_due(conn, OWNER, PARAMS):
        run_stacking(conn, OWNER, PARAMS)


def _between(first: list[float], second: list[float]) -> list[float]:
    total = [a + b for a, b in zip(first, second, strict=True)]
    norm = math.sqrt(sum(value * value for value in total))
    return [value / norm for value in total]


def test_a_reindexed_vector_that_no_longer_looks_alike_leaves_the_stack(settings):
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


def test_a_reindexed_vector_that_now_looks_alike_joins_the_stack(conn):
    _burst(conn, photo_ids=(1, 2))
    add_indexed_photo(conn, 3, vector=unit_vector(UNLIKE_AXIS), shot_at=shot(10))
    run_stacking(conn, OWNER, PARAMS)
    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2})}

    write_vector(conn, 3, look_alike(0.97, 3))
    _stack_if_due(conn)

    assert stack_sets(list_stacks(conn, OWNER)) == {frozenset({1, 2, 3})}


def test_a_chosen_cover_stays_the_cover_when_a_reindexed_photo_joins_its_stack(conn):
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


def test_two_stacks_merged_by_a_reindexed_photo_keep_the_latest_chosen_cover(conn):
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
