"""The upload progress of one account (design §3.2, §13): its failed files, job counts
and speed. Another account sees none of them."""

import re

import pytest
from fastapi.testclient import TestClient

from config import Settings
from tests.factories import add_photo
from tests.pages import visible_text
from web.app import create_app

PASSWORD = "pass8chr"
FAILED_PATH = "Family/2024 Clinic/IMG_0042.HEIC"
FAILED_ERROR = "cannot decode this file"
DONE_TIMES = ("2026-01-01T00:00:00", "2026-01-01T00:00:01")


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    )
    return create_app(settings)


def _account(app, login: str) -> TestClient:
    client = TestClient(app)
    assert client.post("/signup", data={"login": login, "password": PASSWORD},
                       follow_redirects=False).status_code == 303
    return client


@pytest.fixture
def first_accounts_work(app) -> None:
    """Owner 1 (the first account): one failed file and two captions done 1 s apart."""
    conn = app.state.context.conn
    failed = add_photo(conn, owner_id=1, content_hash="f1" * 32, sources=(FAILED_PATH,))
    conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, error, updated_at)"
        " VALUES (?, 'thumbnail', 'failed', ?, ?)",
        (failed, FAILED_ERROR, DONE_TIMES[0]),
    )
    for n, when in enumerate(DONE_TIMES):
        done = add_photo(conn, owner_id=1, content_hash=f"d{n}" * 32)
        conn.execute(
            "INSERT INTO jobs(photo_id, stage, status, updated_at) VALUES (?, 'caption', 'done', ?)",
            (done, when),
        )


def _counts(body: str) -> list[tuple[int, int]]:
    return [(int(done), int(pending))
            for done, pending in re.findall(r"(\d+) done · (\d+) pending", visible_text(body))]


def test_the_owner_sees_its_failed_files_counts_and_speed(app, first_accounts_work):
    owner = _account(app, "upl_anna")

    body = owner.get("/upload/progress").text

    text = visible_text(body)
    assert FAILED_PATH in text and FAILED_ERROR in text
    assert (2, 0) in _counts(body)
    assert "1.0/s" in text


def test_another_account_sees_none_of_the_owners_failed_files(app, first_accounts_work):
    _account(app, "upl_anna")
    other = _account(app, "upl_ben")

    body = other.get("/upload/progress").text

    assert FAILED_PATH not in body
    assert FAILED_ERROR not in body


def test_another_account_sees_no_device_wide_counts_or_speed(app, first_accounts_work):
    _account(app, "upl_anna")
    other = _account(app, "upl_ben")

    body = other.get("/upload/progress").text

    assert _counts(body) and all(counts == (0, 0) for counts in _counts(body))
    text = visible_text(body)
    assert "failed" not in text.casefold()
    assert re.search(r"\d/s\b", text) is None
