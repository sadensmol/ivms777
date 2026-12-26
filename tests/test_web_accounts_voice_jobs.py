"""The voice test, the hearing of takes and the narration rephrase are jobs of one account
(design §3.2): another account never sees, cancels or replaces them."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from config import Settings
from feed.saved_voices import create_voice
from feed.voice_preview import PreviewJob, PreviewText
from tests.pages import Page
from web.app import create_app

PASSWORD = "pass8chr"
OWNER = 1
OTHER = 2
TEST_WORDS = "Grandma reads the secret family recipe aloud"
FAILURE = "the voice model refused the clinic letter"


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


@pytest.fixture
def accounts(app) -> tuple[TestClient, TestClient]:
    clients = []
    for login in ("vj_anna", "vj_ben"):
        client = TestClient(app)
        assert client.post("/signup", data={"login": login, "password": PASSWORD},
                           follow_redirects=False).status_code == 303
        clients.append(client)
    return clients[0], clients[1]


@pytest.fixture
def owners_voice(app) -> int:
    return create_voice(app.state.context.conn, OWNER, "Mum").id


def _owners_test(app, voice_id: int, state: str, **extra) -> None:
    previews = app.state.voice_previews
    job = PreviewJob(voice_id, "en", PreviewText("custom", None, None, TEST_WORDS), "rev")
    with previews.lock:
        previews.run += 1
        previews.state = {"state": state, "run": previews.run, "job": job,
                          "stage": "speaking", "fraction": 0.5, **extra}


def test_the_owner_sees_its_running_voice_test(app, accounts, owners_voice):
    owner, _ = accounts
    _owners_test(app, owners_voice, "running")

    assert TEST_WORDS[:40] in owner.get("/voices/preview").text


def test_another_account_sees_nothing_of_a_running_voice_test(app, accounts, owners_voice):
    _, other = accounts
    _owners_test(app, owners_voice, "running")

    body = other.get("/voices/preview").text

    assert TEST_WORDS[:40] not in body
    [job] = Page(body).find_all("div", id="voice-preview-job")
    assert job.attrs["data-state"] == "idle"
    assert job.attrs["data-voice-id"] != str(owners_voice)


def test_another_account_sees_nothing_of_a_failed_voice_test(app, accounts, owners_voice):
    _, other = accounts
    _owners_test(app, owners_voice, "failed", error=FAILURE)

    assert FAILURE not in other.get("/voices/preview").text


def test_another_accounts_cancel_leaves_the_voice_test_running(app, accounts, owners_voice):
    _, other = accounts
    _owners_test(app, owners_voice, "running")
    run = app.state.voice_previews.run

    other.post("/voices/preview/cancel")

    assert app.state.voice_previews.state["state"] == "running"
    assert app.state.voice_previews.run == run


def test_another_account_cannot_replace_a_running_voice_test(app, accounts, owners_voice):
    _owners_test(app, owners_voice, "running")
    others_voice = create_voice(app.state.context.conn, OTHER, "Dad").id
    job = PreviewJob(others_voice, "en", PreviewText("custom", None, None, "hello"), "rev")

    started = app.state.voice_previews.start_for(job, OTHER)

    assert started is False
    assert app.state.voice_previews.state["job"].voice_id == owners_voice


def test_another_account_cannot_read_or_cancel_a_hearing(app, accounts, owners_voice):
    _, other = accounts
    hearings = app.state.voice_hearings
    with hearings.lock:
        hearings.queue.append(owners_voice)
        hearings.errors[owners_voice] = FAILURE

    read = other.get(f"/voices/hearing?voice={owners_voice}")
    cancel = other.post(f"/voices/hearing/cancel?voice={owners_voice}")

    assert read.status_code == 404 and FAILURE not in read.text
    assert cancel.status_code == 404
    assert owners_voice in hearings.queue
    assert hearings.errors[owners_voice] == FAILURE


def test_another_account_cannot_replace_a_running_rephrase(app):
    rephrases = app.state.rephrases
    with rephrases.lock:
        rephrases.run += 1
        rephrases.state = {"job": "a" * 32, "key": "memory-0", "language": "en",
                           "owner": OWNER, "state": "running", "stage": "starting",
                           "fraction": 0.0}

    job = rephrases.start("memory-0", SimpleNamespace(language="en"), OTHER)

    assert job is None
    assert rephrases.state["job"] == "a" * 32 and rephrases.state["owner"] == OWNER
