import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from config import Settings
from ivms777_sync.cli import main
from tests.fixtures import jpeg_bytes, sha
from tests.sessions import email_of, mailer_of, sign_up
from tests.test_sync_watch import APP_URL, forward_upload, source_snapshot
from web.app import create_app

LOGIN_A = "watch_alice"
LOGIN_B = "watch_bob"
PASSWORD = "synthetic-watch-password"
WRONG_PASSWORD = "synthetic-wrong-password"


@pytest.fixture
def login_server(settings: Settings) -> Iterator[TestClient]:
    settings.data_dir = settings.data_dir / "app-data"
    settings.data_dir.mkdir()
    settings.inline_drain = False
    settings.require_login = True
    with TestClient(create_app(settings), follow_redirects=False) as client:
        assert (
            sign_up(client, LOGIN_A, PASSWORD).status_code == 303
        )
        assert (
            sign_up(client, LOGIN_B, PASSWORD).status_code == 303
        )
        yield client


def _answers(server: TestClient) -> Callable[[str], str]:
    """What the person types at a prompt: the login, or the code the app just emailed."""

    def answer(prompt: str) -> str:
        if prompt.startswith("Login"):
            return LOGIN_B
        return mailer_of(server).last_code(email_of(LOGIN_B))

    return answer


@pytest.mark.parametrize(
    "explicit_login", [pytest.param(True, id="explicit-login"), pytest.param(False, id="first-401")]
)
def test_watch_logs_in_uploads_for_its_account_and_stops_cleanly(
    tmp_path: Path,
    login_server: TestClient,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    explicit_login: bool,
) -> None:
    roots = [
        tmp_path / name for name in (("Pictures",) if explicit_login else ("Pictures", "Backup"))
    ]
    expected_hashes = set()
    for root, color in zip(roots, ("red", "blue"), strict=False):
        root.mkdir()
        data = jpeg_bytes(color=color)
        (root / "photo.jpg").write_bytes(data)
        expected_hashes.add(sha(data))
    before = [source_snapshot(root) for root in roots]
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return forward_upload(login_server, request)

    client = httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(handle))
    args = ["watch", *map(str, roots), "--url", APP_URL]
    if explicit_login:
        args.extend(["--login", LOGIN_B])
    with (
        patch("httpx.Client", autospec=True, return_value=client),
        patch("builtins.input", autospec=True, side_effect=_answers(login_server)),
        patch("getpass.getpass", autospec=True, return_value=PASSWORD),
        patch("time.sleep", autospec=True, side_effect=[None, KeyboardInterrupt]),
        caplog.at_level(logging.INFO),
    ):
        result = main(args)

    assert result == 130
    conn = login_server.app.state.context.conn
    owner_id = conn.execute("SELECT id FROM accounts WHERE login = ?", (LOGIN_B,)).fetchone()[0]
    assert {tuple(row) for row in conn.execute("SELECT owner_id, content_hash FROM photos")} == {
        (owner_id, digest) for digest in expected_hashes
    }
    assert {row[0] for row in conn.execute("SELECT owner_id FROM uploads")} == {owner_id}
    assert sum(request.url.path == "/login" for request in requests) == 1
    assert client.is_closed
    output = capsys.readouterr()
    visible = f"{output.out}\n{output.err}\n{caplog.text}"
    for stage in ("scan", "hash", "upload", "wait"):
        assert stage in visible.lower()
    assert re.search(r"\d+\s*/\s*\d+", visible)
    assert "%" in visible
    assert re.search(r"ctrl[-+]c", visible, re.IGNORECASE)
    assert PASSWORD not in visible
    assert "ivms777_session=" not in visible
    assert [source_snapshot(root) for root in roots] == before


@pytest.mark.parametrize("refusal", ["wrong-password", "expired-session", "forbidden"])
def test_watch_stops_on_auth_refusal_without_uploading_or_reprompting(
    tmp_path: Path,
    login_server: TestClient,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    refusal: str,
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    (root / "photo.jpg").write_bytes(jpeg_bytes())
    before = source_snapshot(root)
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/upload/probe":
            if refusal == "expired-session":
                login_server.app.state.context.conn.execute(
                    "UPDATE account_sessions SET expires_at = '2000-01-01T00:00:00+00:00'"
                )
            elif refusal == "forbidden":
                return httpx.Response(403, json={"detail": "Forbidden"})
        return forward_upload(login_server, request)

    client = httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(handle))
    password = WRONG_PASSWORD if refusal == "wrong-password" else PASSWORD
    with (
        patch("httpx.Client", autospec=True, return_value=client),
        patch("builtins.input", autospec=True, side_effect=_answers(login_server)),
        patch("getpass.getpass", autospec=True, return_value=password) as password_prompt,
        patch("time.sleep", autospec=True, side_effect=[None, KeyboardInterrupt]),
        caplog.at_level(logging.INFO),
    ):
        result = main(["watch", str(root), "--url", APP_URL, "--login", LOGIN_B])

    assert result == 1
    assert password_prompt.call_count == 1
    assert sum(request.url.path == "/login" for request in requests) == 1
    assert not any(request.url.path == "/api/upload/file" for request in requests)
    assert (
        login_server.app.state.context.conn.execute("SELECT count(*) FROM photos").fetchone()[0]
        == 0
    )
    assert client.is_closed
    output = capsys.readouterr()
    visible = f"{output.out}\n{output.err}\n{caplog.text}"
    assert re.search(r"login|log in|auth|permission|forbidden|401|403", visible, re.IGNORECASE)
    assert PASSWORD not in visible
    assert WRONG_PASSWORD not in visible
    assert "ivms777_session=" not in visible
    assert source_snapshot(root) == before


@pytest.mark.parametrize(
    "invalid",
    [
        "no-folder",
        "no-url",
        "missing-folder",
        "file-root",
        "scheme",
        "credentials",
        "query",
        "fragment",
    ],
)
def test_watch_rejects_invalid_arguments(tmp_path: Path, invalid: str) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    args = ["watch", str(root), "--url", APP_URL]
    if invalid == "no-folder":
        args = ["watch", "--url", APP_URL]
    elif invalid == "no-url":
        args = ["watch", str(root)]
    elif invalid == "missing-folder":
        args[1] = str(root / "missing")
    elif invalid == "file-root":
        photo = root / "photo.jpg"
        photo.write_bytes(jpeg_bytes())
        args[1] = str(photo)
    else:
        args[-1] = {
            "scheme": "file:///photos",
            "credentials": "http://synthetic:password@photos.test",
            "query": f"{APP_URL}?account=other",
            "fragment": f"{APP_URL}#photos",
        }[invalid]

    with pytest.raises(SystemExit) as refused:
        main(args)

    assert refused.value.code == 2


@pytest.mark.parametrize("stage", ["start", "probe"])
def test_watch_stops_on_an_answer_that_is_not_from_the_app(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, stage: str
) -> None:
    # Regression: a 200 answer that was not app JSON (wrong --url, captive portal) crashed the command.
    root = tmp_path / "Pictures"
    root.mkdir()
    (root / "photo.jpg").write_bytes(jpeg_bytes())
    before = source_snapshot(root)
    requests = []

    def portal(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if stage == "probe" and request.url.path == "/api/upload/start":
            return httpx.Response(200, json={"upload_id": 1})
        if stage == "probe" and request.url.path == "/api/upload/probe":
            return httpx.Response(200, json=["not", "an", "answer"])
        return httpx.Response(200, html="<html><body>Sign in to the network</body></html>")

    client = httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(portal))
    with (
        patch("httpx.Client", autospec=True, return_value=client),
        patch("time.sleep", autospec=True, side_effect=[None, None, KeyboardInterrupt]),
        caplog.at_level(logging.INFO),
    ):
        result = main(["watch", str(root), "--url", APP_URL])

    assert result == 1
    assert stage in caplog.text.lower()
    assert not any(request.url.path == "/api/upload/file" for request in requests)
    assert client.is_closed
    assert source_snapshot(root) == before


@pytest.mark.parametrize("nesting", ["outer-first", "inner-first", "symlinked-inner"])
def test_watch_refuses_a_folder_inside_another(tmp_path: Path, nesting: str) -> None:
    # Regression: nested roots shared per-path state, so a photo was sent after one scan.
    outer = tmp_path / "Pictures"
    inner = outer / "2024"
    inner.mkdir(parents=True)
    link = tmp_path / "recent"
    link.symlink_to(inner, target_is_directory=True)
    folders = {
        "outer-first": [outer, inner],
        "inner-first": [inner, outer],
        "symlinked-inner": [outer, link],
    }[nesting]

    with (
        patch("time.sleep", autospec=True, side_effect=KeyboardInterrupt),
        pytest.raises(SystemExit) as refused,
    ):
        main(["watch", *map(str, folders), "--url", APP_URL])

    assert refused.value.code == 2


@pytest.mark.parametrize(
    "args",
    [pytest.param(["--help"], id="command"), pytest.param(["watch", "--help"], id="watch")],
)
def test_help_exits_successfully(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as helped:
        main(args)

    assert helped.value.code == 0
    assert "watch" in capsys.readouterr().out.lower()


class _BotCheckRefused:
    """The app's Turnstile check as it answers a request without a browser token."""

    def passes(self, token: str, remote_ip: str | None) -> bool:
        return False


def test_watch_login_stops_with_the_turnstile_reason_when_the_app_checks_for_bots(
    tmp_path: Path,
    login_server: TestClient,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Review B1: with the Turnstile keys set, /login answers 400 and the command said only
    # "the app answered 400".
    root = tmp_path / "Pictures"
    root.mkdir()
    (root / "photo.jpg").write_bytes(jpeg_bytes())
    login_server.app.state.context.turnstile = _BotCheckRefused()
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return forward_upload(login_server, request)

    client = httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(handle))
    with (
        patch("httpx.Client", autospec=True, return_value=client),
        patch("builtins.input", autospec=True, side_effect=_answers(login_server)) as code_prompt,
        patch("getpass.getpass", autospec=True, return_value=PASSWORD),
        patch("time.sleep", autospec=True, side_effect=[None, KeyboardInterrupt]),
        caplog.at_level(logging.INFO),
    ):
        result = main(["watch", str(root), "--url", APP_URL, "--login", LOGIN_B])

    output = capsys.readouterr()
    visible = f"{output.out}\n{output.err}\n{caplog.text}"
    assert result == 1
    assert [request.url.path for request in requests] == ["/login"]
    assert code_prompt.call_count == 0
    assert "Turnstile" in visible
    assert "the app answered 400" not in visible
    assert PASSWORD not in visible
