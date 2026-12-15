"""Regression tests (TECH-64 PR round 2): near-duplicate stacks belong to the logged-in
account (design §3.2, §6.3): the library tiles, the stack count, the /stacks page, its
actions and its job line, and the worker's stacking pass."""

import pytest
from fastapi.testclient import TestClient

from ingest.pipeline import drain_pass
from ingest.stacks import StackState, get_stack, job_status, list_stacks
from ingest.vocab import load_vocab
from tests.stacks_qa.support import (
    add_indexed_photo,
    grid_tiles,
    seed_running_job,
    seed_stack,
    shot,
    stack_id_of,
    stack_sets,
    tile_photo_id,
    unit_vector,
)
from web.app import VOCAB_PATH, create_app
from web.deps import build_context

PASSWORD = "pass8chr"
ALICE_LOGIN = "stacks_alice"
BOBBY_LOGIN = "stacks_bobby"
ALICE, BOBBY = 1, 2
ALICE_BURST, ALICE_PAIR, BOBBY_BURST = (1, 2, 3), (4, 5), (11, 12, 13)
PAIR_START_SECONDS = 3600
GRID = "/library/page?offset=0"
RUNNING_STAGE = "Comparing photos"


@pytest.fixture
def app(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.require_login = True
    settings.inline_drain = False
    return create_app(settings)


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert client.post("/signup", data={"login": login, "password": PASSWORD},
                       follow_redirects=False).status_code == 303
    return client


def _burst(conn, owner_id: int, photo_ids: tuple[int, ...], start: int = 0) -> None:
    for index, photo_id in enumerate(photo_ids):
        add_indexed_photo(conn, photo_id, vector=unit_vector(0),
                          shot_at=shot(start + 5 * index), owner_id=owner_id)


@pytest.fixture
def accounts(app) -> dict:
    """Alice (account 1) has two stacks, Bobby (account 2) has one."""
    alice = _account(app, ALICE_LOGIN)
    bobby = _account(app, BOBBY_LOGIN)
    conn = app.state.context.conn
    _burst(conn, ALICE, ALICE_BURST)
    _burst(conn, ALICE, ALICE_PAIR, start=PAIR_START_SECONDS)
    _burst(conn, BOBBY, BOBBY_BURST)
    return {
        "alice": alice, "bobby": bobby, "conn": conn,
        "alice_burst": seed_stack(conn, cover_id=1, photo_ids=ALICE_BURST, owner_id=ALICE),
        "alice_pair": seed_stack(conn, cover_id=4, photo_ids=ALICE_PAIR, owner_id=ALICE),
        "bobby_burst": seed_stack(conn, cover_id=11, photo_ids=BOBBY_BURST, owner_id=BOBBY),
    }


def _thumbs(body: str, photo_ids: tuple[int, ...]) -> set[int]:
    return {photo_id for photo_id in photo_ids if f'src="/thumb/{photo_id}"' in body}


def test_each_accounts_library_collapses_its_own_stack_into_one_tile(accounts):
    tiles = grid_tiles(accounts["bobby"].get(GRID).text)

    assert [tile_photo_id(tile) for tile in tiles] == [11]
    assert stack_id_of(tiles[0]["href"]) == accounts["bobby_burst"]
    assert tiles[0]["stack_badge"] is not None and "3" in tiles[0]["stack_badge"]


def test_the_stack_count_of_the_library_is_the_accounts_own(accounts):
    assert "Review stacks (2)" in accounts["alice"].get("/library").text
    assert "Review stacks (1)" in accounts["bobby"].get("/library").text


def test_the_review_page_lists_only_the_accounts_own_stacks(accounts):
    every_photo = ALICE_BURST + ALICE_PAIR + BOBBY_BURST

    alice_page = accounts["alice"].get("/stacks")
    bobby_page = accounts["bobby"].get("/stacks")

    assert alice_page.status_code == 200 and bobby_page.status_code == 200
    assert _thumbs(alice_page.text, every_photo) == set(ALICE_BURST + ALICE_PAIR)
    assert _thumbs(bobby_page.text, every_photo) == set(BOBBY_BURST)


def test_make_cover_in_another_accounts_stack_is_refused(accounts):
    response = accounts["bobby"].post(f"/stacks/{accounts['alice_burst']}/cover",
                                      data={"photo_id": "2"})

    assert response.status_code == 404
    stack = get_stack(accounts["conn"], ALICE, accounts["alice_burst"])
    assert stack is not None and (stack.cover_id, stack.cover_chosen) == (1, False)


def test_make_cover_in_the_accounts_own_stack_is_kept(accounts):
    response = accounts["bobby"].post(f"/stacks/{accounts['bobby_burst']}/cover",
                                      data={"photo_id": "13"})

    assert response.status_code == 200
    stack = get_stack(accounts["conn"], BOBBY, accounts["bobby_burst"])
    assert stack is not None and (stack.cover_id, stack.cover_chosen) == (13, True)


def test_remove_from_another_accounts_stack_is_refused(accounts):
    response = accounts["bobby"].post(f"/stacks/{accounts['alice_burst']}/remove",
                                      data={"photo_id": "3"})

    assert response.status_code == 404
    assert stack_sets(list_stacks(accounts["conn"], ALICE)) == {
        frozenset(ALICE_BURST), frozenset(ALICE_PAIR)}


def test_find_stacks_again_queues_a_run_for_the_requesting_account_only(accounts):
    response = accounts["bobby"].post("/stacks/run")

    assert response.status_code == 200
    requested = {row["owner_id"] for row in accounts["conn"].execute(
        "SELECT owner_id FROM stack_runs WHERE requested_at IS NOT NULL")}
    assert requested == {BOBBY}


def test_cancel_stops_the_requesting_accounts_job_only(accounts):
    seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=ALICE)
    seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=BOBBY)

    assert accounts["bobby"].post("/stacks/cancel").status_code == 200

    cancelled = {row["owner_id"] for row in accounts["conn"].execute(
        "SELECT owner_id FROM stack_runs WHERE cancel_requested_at IS NOT NULL")}
    assert cancelled == {BOBBY}


@pytest.mark.parametrize("page", ["/stacks", "/upload", "/stacks/job"])
def test_the_job_line_shows_only_the_accounts_own_running_job(accounts, page):
    seed_running_job(accounts["conn"], stage=RUNNING_STAGE, done=40, total=100, owner_id=ALICE)

    alice_body = accounts["alice"].get(page).text
    bobby_body = accounts["bobby"].get(page).text

    assert RUNNING_STAGE in alice_body and "40%" in alice_body
    assert RUNNING_STAGE not in bobby_body


def test_a_drain_pass_stacks_every_accounts_photos_under_its_own_account(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    context = build_context(settings)
    _burst(context.conn, ALICE, ALICE_BURST)
    _burst(context.conn, BOBBY, BOBBY_BURST)

    drain_pass(context, load_vocab(VOCAB_PATH))

    assert stack_sets(list_stacks(context.conn, ALICE)) == {frozenset(ALICE_BURST)}
    assert stack_sets(list_stacks(context.conn, BOBBY)) == {frozenset(BOBBY_BURST)}


def test_find_stacks_again_of_an_account_with_no_photos_ends_after_a_drain_pass(app):
    _account(app, ALICE_LOGIN)
    bobby = _account(app, BOBBY_LOGIN)
    conn = app.state.context.conn
    _burst(conn, ALICE, ALICE_BURST)
    assert bobby.post("/stacks/run").status_code == 200

    drain_pass(app.state.context, load_vocab(VOCAB_PATH))

    assert job_status(conn, BOBBY).state == StackState.IDLE
    assert "starting soon" not in bobby.get("/stacks/job").text
