import pytest
from fastapi.testclient import TestClient

from config import Settings
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from web.app import create_app


@pytest.fixture
def fake_models(settings, monkeypatch) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile=settings.profile)))._transport
    service = ModelsClient("http://modelsvc", transport=transport)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: service)
    return service


@pytest.fixture
def client(settings, fake_models):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client
