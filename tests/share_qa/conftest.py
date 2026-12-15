import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import Settings
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from player.app import create_player
from tests.share_qa.support import (
    OTHER_OWNER,
    PLAYER_BASE,
    QUICK_HOST,
    LazyClient,
    Library,
    build_library,
    share_settings,
)
from web.app import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return share_settings(tmp_path)


@pytest.fixture
def library(settings, conn) -> Library:
    return build_library(conn, settings)


@pytest.fixture
def fake_models(settings, monkeypatch) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile=settings.profile)))._transport
    service = ModelsClient("http://modelsvc", transport=transport)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    return service


@pytest.fixture
def player(settings, library) -> Iterator[TestClient]:
    """The player app alone, on the library's data folder; HTTPS, as behind the tunnel."""
    with TestClient(create_player(settings), base_url=PLAYER_BASE) as client:
        yield client


@pytest.fixture
def app_client(settings, library, fake_models) -> Iterator[LazyClient]:
    """The main app of owner 1, built on its first use."""
    client = LazyClient(lambda: create_app(settings))
    yield client
    client.close()


@pytest.fixture
def other_app_client(settings, library, fake_models) -> Iterator[LazyClient]:
    """The main app of owner 2, on the same database, built on its first use."""
    other = share_settings(settings.data_dir, owner_id=OTHER_OWNER)
    client = LazyClient(lambda: create_app(other))
    yield client
    client.close()


class _QuickTunnelMetrics(BaseHTTPRequestHandler):
    """cloudflared's metrics endpoint: `/quicktunnel` names the quick tunnel's host."""

    def do_GET(self) -> None:
        if self.path != "/quicktunnel":
            self.send_error(404)
            return
        body = json.dumps({"hostname": QUICK_HOST}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def quick_tunnel() -> Iterator[str]:
    """The metrics address of a running quick tunnel."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _QuickTunnelMetrics)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
