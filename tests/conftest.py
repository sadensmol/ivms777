import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import Settings
from db.connection import connect, migrate
from inference.models_client import ModelsClient
from models import catalog
from modelsvc.app import create_models_app
from tests.fixtures import ColorCaptionBackend, ColorEmbedder
from web.deps import AppContext, build_context


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Fake embedder keeps the suite offline and instant; the real SigLIP (torch)
    # is exercised only by the slow-marked test and by hand. No `text_embed_model`
    # override: the §9 caption embedder is named by the `text_embed` SLOT (§4.1), and
    # an override that is not a catalog key is ignored by the resolver anyway — a test
    # that cares about the name stores one (`model_slot.text_embed`).
    # `models_base_url` is pinned to an unresolvable host on purpose. The mac
    # profile now defaults to localhost:9000 (everything is host-native, §3.1),
    # so a developer running `make up` would otherwise have the suite talk to
    # their LIVE models service. The suite is offline and hermetic.
    # `require_login=False`: these suites test their features as the single owner; the
    # account tests build their own settings with login on (§3.2).
    return Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=False,
    )


@pytest.fixture
def conn(settings: Settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    c = connect(settings.db_path)
    migrate(c)
    yield c
    c.close()


@pytest.fixture
def jetson_without_voice_copy(monkeypatch):
    """The Jetson with no voice-copy entry and no Whisper: a profile that cannot speak a
    saved voice. Every profile clones now, but the "not available" path still serves one
    that does not (§11.1). The catalog helpers read both tuples at call time."""
    monkeypatch.setattr(catalog, "CATALOG", tuple(
        entry for entry in catalog.CATALOG if not (entry.clones and "jetson" in entry.profiles)))
    monkeypatch.setattr(catalog, "TRANSCRIBERS", tuple(
        dataclasses.replace(entry, profiles=tuple(p for p in entry.profiles if p != "jetson"))
        for entry in catalog.TRANSCRIBERS))


CLIP_WORDS = {"red": "barn", "green": "field", "blue": "sea"}


@pytest.fixture
def color_models(monkeypatch) -> ColorCaptionBackend:
    backend = ColorCaptionBackend(dict(CLIP_WORDS))
    transport = TestClient(create_models_app(backend))._transport
    monkeypatch.setattr(
        Settings, "build_embedder", lambda self, conn=None: (ColorEmbedder(), "fake")
    )
    monkeypatch.setattr(
        Settings, "build_models_client",
        lambda self: ModelsClient("http://modelsvc", transport=transport),
    )
    return backend


@pytest.fixture
def media_ctx(settings) -> AppContext:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return build_context(settings)
