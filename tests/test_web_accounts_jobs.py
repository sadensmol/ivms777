"""Long jobs of several accounts (design §3.2): a waiting film or memories build of one
account is never dropped by another account's request; each one gets its turn."""

import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from accounts.store import csrf_token
from albums.memory_store import Memory, replace_memories
from config import Settings
from tests.factories import add_photo
from tests.pages import visible_text
from web.accounts_api import CSRF_HEADER, SESSION_COOKIE
from web.app import create_app

PASSWORD = "pass8chr"
LOGINS = ("jobs_anna", "jobs_ben", "jobs_cleo")
MEMORY = "memory-0"
WAIT_S = 10


class _Held:
    """Stands in for a long job: records the account of every run, and holds the first
    run until the test releases it, so the others must wait behind it."""

    def __init__(self) -> None:
        self.owners: list[tuple] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def record(self, entry: tuple) -> None:
        with self._lock:
            first = not self.owners
            self.owners.append(entry)
        if first:
            self.entered.set()
            self.release.wait(WAIT_S)


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


@pytest.fixture
def accounts(app) -> list[TestClient]:
    clients = []
    for login in LOGINS:
        client = TestClient(app, follow_redirects=False)
        assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
        client.headers[CSRF_HEADER] = csrf_token(client.cookies[SESSION_COOKIE])
        clients.append(client)
    return clients


def _join_all(app, field: str) -> None:
    # A finishing job starts the next one on a new thread: wait for the whole line.
    while (thread := getattr(app.state, field)) is not None:
        thread.join(WAIT_S)
        if getattr(app.state, field) is thread:
            return


def test_every_account_waiting_for_memories_gets_its_build_in_turn(app, accounts, monkeypatch):
    held = _Held()
    monkeypatch.setattr(
        "web.app.build_memories",
        lambda conn, client, model, owner_id, **kw: held.record((owner_id,)),
    )
    anna, ben, cleo = accounts
    try:
        anna.post("/organize/memories/rebuild")
        assert held.entered.wait(WAIT_S)
        ben.post("/organize/memories/rebuild")
        cleo.post("/organize/memories/rebuild")

        ben_sees = visible_text(ben.get("/organize/memories/progress").text)
        cleo_sees = visible_text(cleo.get("/organize/memories/progress").text)
    finally:
        held.release.set()
        _join_all(app, "memories_build_thread")

    assert "Waiting for another account" in ben_sees
    assert "Waiting for another account" in cleo_sees
    assert held.owners == [(1,), (2,), (3,)]


def test_a_second_rebuild_of_a_waiting_account_keeps_one_place_in_line(app, accounts, monkeypatch):
    held = _Held()
    monkeypatch.setattr(
        "web.app.build_memories",
        lambda conn, client, model, owner_id, **kw: held.record((owner_id,)),
    )
    anna, ben, _ = accounts
    try:
        anna.post("/organize/memories/rebuild")
        assert held.entered.wait(WAIT_S)
        ben.post("/organize/memories/rebuild")
        ben.post("/organize/memories/rebuild")
    finally:
        held.release.set()
        _join_all(app, "memories_build_thread")

    assert held.owners == [(1,), (2,)]


@pytest.fixture
def films(app, accounts, monkeypatch) -> _Held:
    conn = app.state.context.conn
    for owner_id in (1, 2, 3):
        ids = [add_photo(conn, owner_id=owner_id, content_hash=f"o{owner_id}p{n}",
                         shot_at=f"2025-07-12T1{n}:00:00") for n in range(3)]
        replace_memories(conn, owner_id, [Memory("Beach day", "Warm.", ids, "sig")])
    held = _Held()
    monkeypatch.setattr(Settings, "build_models_client", lambda self: object())
    monkeypatch.setattr(
        "web.app.build_presentation",
        lambda conn, client, audio, owner_id, group_id, *, language, **kw:
            held.record((owner_id, language)),
    )
    return held


def test_a_waiting_film_of_another_account_keeps_its_turn_when_the_running_account_asks_again(
        app, accounts, films):
    anna, ben, _ = accounts
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert films.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "ru"})

        ben_sees = visible_text(ben.get(f"/feed/{MEMORY}/prepare/progress?lang=en").text)
        anna_sees = visible_text(anna.get(f"/feed/{MEMORY}/prepare/progress?lang=ru").text)
    finally:
        films.release.set()
        _join_all(app, "feed_build_thread")

    assert "waiting for" in ben_sees
    assert "waiting for" in anna_sees
    assert films.owners == [(1, "en"), (2, "en"), (1, "ru")]


def test_three_accounts_get_their_films_in_the_order_asked(app, accounts, films):
    anna, ben, cleo = accounts
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert films.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        cleo.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
    finally:
        films.release.set()
        _join_all(app, "feed_build_thread")

    assert films.owners == [(1, "en"), (2, "en"), (3, "en")]


def test_a_cancel_drops_only_the_accounts_own_waiting_film(app, accounts, films):
    anna, ben, cleo = accounts
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert films.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        cleo.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        ben.post(f"/feed/{MEMORY}/cancel", data={"lang": "en"})
    finally:
        films.release.set()
        _join_all(app, "feed_build_thread")

    assert films.owners == [(1, "en"), (3, "en")]


class _FilmRuns:
    """`build_presentation` for the cancel-gap cases: holds the first film until the
    test releases it, records each film's account, language and whether it was
    cancelled when it ended, and the most films that ever ran at once."""

    def __init__(self) -> None:
        self.ended: list[tuple[int, str, bool]] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.most_at_once = 0
        self._running = 0
        self._lock = threading.Lock()

    def __call__(self, conn, client, audio, owner_id, group_id, *, language, cancelled, **kw):
        with self._lock:
            first = not self.entered.is_set()
            self._running += 1
            self.most_at_once = max(self.most_at_once, self._running)
        if first:
            self.entered.set()
            self.release.wait(WAIT_S)
        with self._lock:
            self._running -= 1
            self.ended.append((owner_id, language, cancelled()))


@pytest.fixture
def film_runs(app, accounts, films, monkeypatch) -> _FilmRuns:
    runs = _FilmRuns()
    monkeypatch.setattr("web.app.build_presentation", runs)
    return runs


def test_a_film_started_while_a_cancelled_film_finishes_waits_and_is_never_cancelled(
        app, accounts, film_runs):
    anna, ben, cleo = accounts
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert film_runs.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        anna.post(f"/feed/{MEMORY}/cancel", data={"lang": "en"})
        cleo.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
    finally:
        film_runs.release.set()
        _join_all(app, "feed_build_thread")

    assert film_runs.ended == [(1, "en", True), (2, "en", False), (3, "en", False)]
    assert film_runs.most_at_once == 1


def test_an_own_prepare_after_a_cancel_waits_behind_the_account_already_waiting(
        app, accounts, film_runs):
    anna, ben, _ = accounts
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert film_runs.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        anna.post(f"/feed/{MEMORY}/cancel", data={"lang": "en"})
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "ru"})
    finally:
        film_runs.release.set()
        _join_all(app, "feed_build_thread")

    assert film_runs.ended == [(1, "en", True), (2, "en", False), (1, "ru", False)]
    assert film_runs.most_at_once == 1


class _StartFails(threading.Thread):
    """A job thread whose `start()` raises on the chosen calls, as it does when the
    process can make no new thread."""

    calls = 0
    failing: frozenset[int] = frozenset()

    def start(self) -> None:
        type(self).calls += 1
        if type(self).calls in self.failing:
            raise RuntimeError("can't start new thread")
        super().start()


def _failing_thread_starts(monkeypatch, *failing: int) -> None:
    starts = type("Starts", (_StartFails,), {"calls": 0, "failing": frozenset(failing)})
    monkeypatch.setattr("web.app.threading", SimpleNamespace(**{**vars(threading), "Thread": starts}))


def test_a_handover_whose_models_client_fails_frees_the_slot_for_the_next_film(
        app, accounts, film_runs, monkeypatch):
    anna, ben, cleo = accounts
    calls = []

    def models_client(self):
        calls.append(1)
        if len(calls) == 2:     # the handover to the waiting film
            raise ConnectionError("database is locked")
        return object()

    monkeypatch.setattr(Settings, "build_models_client", models_client)
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert film_runs.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
    finally:
        film_runs.release.set()
        _join_all(app, "feed_build_thread")
    cleo.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
    _join_all(app, "feed_build_thread")

    assert [owner for owner, _, _ in film_runs.ended] == [1, 3]
    assert app.state.feed_slot_busy is False
    assert app.state.feed_building is None


def test_a_handover_whose_thread_cannot_start_moves_on_to_the_next_film(
        app, accounts, film_runs, monkeypatch):
    anna, ben, cleo = accounts
    _failing_thread_starts(monkeypatch, 2)
    try:
        anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert film_runs.entered.wait(WAIT_S)
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        cleo.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
    finally:
        film_runs.release.set()
        _join_all(app, "feed_build_thread")

    assert [owner for owner, _, _ in film_runs.ended] == [1, 3]
    assert app.state.feed_slot_busy is False
    assert app.state.feed_building is None


def test_a_prepare_whose_thread_cannot_start_shows_no_film_being_made(
        app, accounts, film_runs, monkeypatch):
    anna, ben, _ = accounts
    _failing_thread_starts(monkeypatch, 1)

    anna.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})

    assert app.state.feed_building is None
    assert app.state.feed_slot_busy is False
    try:
        ben.post(f"/feed/{MEMORY}/prepare", data={"lang": "en"})
        assert film_runs.entered.wait(WAIT_S)
    finally:
        film_runs.release.set()
        _join_all(app, "feed_build_thread")
    assert [owner for owner, _, _ in film_runs.ended] == [2]


def test_a_memories_handover_whose_thread_cannot_start_moves_on_to_the_next_account(
        app, accounts, monkeypatch):
    held = _Held()
    monkeypatch.setattr(
        "web.app.build_memories",
        lambda conn, client, model, owner_id, **kw: held.record((owner_id,)),
    )
    _failing_thread_starts(monkeypatch, 2)
    anna, ben, cleo = accounts
    try:
        anna.post("/organize/memories/rebuild")
        assert held.entered.wait(WAIT_S)
        ben.post("/organize/memories/rebuild")
        cleo.post("/organize/memories/rebuild")
    finally:
        held.release.set()
        _join_all(app, "memories_build_thread")

    assert held.owners == [(1,), (3,)]
    assert app.state.memories_building is False


def test_a_memories_rebuild_whose_thread_cannot_start_leaves_no_build_running(
        app, accounts, monkeypatch):
    held = _Held()
    monkeypatch.setattr(
        "web.app.build_memories",
        lambda conn, client, model, owner_id, **kw: held.record((owner_id,)),
    )
    _failing_thread_starts(monkeypatch, 1)
    anna, ben, _ = accounts

    anna.post("/organize/memories/rebuild")

    assert app.state.memories_building is False
    try:
        ben.post("/organize/memories/rebuild")
        assert held.entered.wait(WAIT_S)
    finally:
        held.release.set()
        _join_all(app, "memories_build_thread")
    assert held.owners == [(2,)]
