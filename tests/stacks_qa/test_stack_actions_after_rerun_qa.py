"""Regression tests (TECH-64 review B1): a stacking run renumbers the stacks, so a review
card shown before the run posts an old stack id. Its actions still work on the photo's
current stack; a photo in no stack answers 404 with the "no longer a stack" card; a run
that replaces the stacks during an action answers that card, never a 500."""

import pytest
from fastapi.testclient import TestClient

import web.stacks_api
from db.connection import connect
from embedding.store import write_vector
from ingest.stacks import (
    StackOutcome,
    StackParams,
    get_stack,
    list_stacks,
    request_cancel,
    request_run,
    run_stacking,
    stack_membership,
    stacking_due,
)
from tests.stacks_qa.support import OWNER, add_indexed_photo, look_alike, shot, unit_vector
from web.app import create_app

PARAMS = StackParams(min_cosine=0.92, max_gap_seconds=60.0)
GONE_CARD = 'class="stack-card gone"'
LATER_BURST_SECONDS = 3600


@pytest.fixture
def app(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def conn(app):
    return app.state.context.conn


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


def test_an_old_card_acts_on_the_photos_current_stack_after_a_rerun(client, conn):
    first_id, second_id = _two_bursts(conn)
    _rerun_after_removing_photo_3(client, conn, first_id)
    current = stack_membership(conn, OWNER)[12]
    assert current.stack_id != second_id

    response = client.post(f"/stacks/{second_id}/cover", data={"photo_id": "12"})

    assert response.status_code == 200
    assert f'id="stack-{current.stack_id}"' in response.text
    stack = get_stack(conn, OWNER, current.stack_id)
    assert stack is not None and (stack.cover_id, stack.cover_chosen) == (12, True)


def test_an_old_card_for_a_photo_in_no_stack_answers_404_with_the_gone_card(client, conn):
    first_id, _ = _two_bursts(conn)
    _rerun_after_removing_photo_3(client, conn, first_id)

    response = client.post(f"/stacks/{first_id}/remove", data={"photo_id": "3"})

    assert response.status_code == 404
    assert GONE_CARD in response.text
    assert f'id="stack-{first_id}"' in response.text


def test_a_run_that_replaces_the_stacks_during_an_action_answers_the_gone_card(
        client, conn, settings, monkeypatch):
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
    assert GONE_CARD in response.text
    assert list_stacks(conn, OWNER) == []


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
