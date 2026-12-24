import inspect
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import PROFILE_DEFAULTS, Settings
from modelsvc.governor import MemoryGovernor


def _governor_headroom_mb() -> int:
    # Read the real default rather than restating 512 — the invariant below must
    # track the governor, not a copy of it that can drift.
    return inspect.signature(MemoryGovernor.__init__).parameters["headroom_mb"].default


@pytest.mark.parametrize("profile", sorted(PROFILE_DEFAULTS))
def test_every_model_fits_its_profile_budget(profile):
    # The governor refuses a load unless `cost + headroom <= ram_budget_mb`
    # (modelsvc/governor.py). A model whose declared cost breaks that can NEVER
    # load, on any amount of free RAM — it is not a tight fit, it is an
    # unsatisfiable config. `gemma-vision` shipped at 5000 against a 5000 jetson
    # budget with a 512 headroom, so every caption raised InsufficientMemory and
    # the whole stage failed on an idle board with 5.6 GB free.
    settings = Settings(profile=profile, data_dir=Path("/tmp/pl"))
    headroom = _governor_headroom_mb()
    unsatisfiable = {
        name: cost
        for name, cost in settings.model_cost_mb.items()  # overrides only; the
        # catalog itself is checked by tests/test_catalog.py
        if cost + headroom > settings.ram_budget_mb
    }
    assert not unsatisfiable, (
        f"{profile}: {unsatisfiable} cannot ever load — each cost + {headroom} MB "
        f"headroom must fit ram_budget_mb={settings.ram_budget_mb}"
    )


def test_defaults_to_mac_profile():
    s = Settings(data_dir=Path("/tmp/pl"))
    assert s.profile == "mac"
    # One gemma4-E2B GGUF on llama-server serves text + vision (plan 16).
    assert s.caption_model == "gemma4-E2B"
    assert s.planner_model == "gemma4-E2B"
    # Metal, never the CPU: `make up` runs the models service host-native, so
    # torch reaches the M-series GPU through MPS (design §3.1).
    assert s.embed_device == "mps"


def test_no_profile_ever_defaults_to_the_cpu():
    # design §3.1: "Everything model-related runs on the GPU — never the CPU.
    # There is no CPU offload, on any profile."
    for profile in ("mac", "jetson", "cloud"):
        assert Settings(profile=profile, data_dir=Path("/tmp/pl")).embed_device != "cpu"


def test_jetson_profile_overrides_model_and_device():
    s = Settings(profile="jetson", data_dir=Path("/tmp/pl"))
    assert s.caption_model == "gemma4-E2B"
    assert s.planner_model == "gemma4-E2B"
    assert s.embed_device == "cuda"


def test_cloud_profile_overrides_model_and_device():
    s = Settings(profile="cloud", data_dir=Path("/tmp/pl"))
    assert s.caption_model == "qwen2.5vl:7b"
    assert s.embed_device == "cuda"


def test_explicit_value_beats_profile_default():
    s = Settings(profile="jetson", data_dir=Path("/tmp/pl"), caption_model="my-vlm:latest")
    assert s.caption_model == "my-vlm:latest"


def test_derived_paths_hang_off_data_dir():
    s = Settings(data_dir=Path("/tmp/pl"))
    assert s.db_path == Path("/tmp/pl/ivms777.db")
    assert s.thumb_dir == Path("/tmp/pl/thumbs")


def test_env_prefix_is_ivms777(monkeypatch):
    monkeypatch.setenv("IVMS777_PROFILE", "cloud")
    monkeypatch.setenv("IVMS777_DATA_DIR", "/tmp/other")
    s = Settings()
    assert s.profile == "cloud"
    assert s.data_dir == Path("/tmp/other")


def test_ram_budget_follows_profile_default(tmp_path):
    mac = Settings(profile="mac", data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True)
    jetson = Settings(profile="jetson", data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True)
    assert mac.ram_budget_mb == 24000
    # 5000, not 6000: app+worker+OS hold ~1.9 GB of the board's 7.4 GB (§8.1).
    assert jetson.ram_budget_mb == 5000


def test_conveyor_profile_defaults():
    jetson = Settings(profile="jetson", data_dir=Path("/tmp/pl"))
    assert jetson.gpu_concurrency == 1
    assert jetson.llm_managed is True
    assert jetson.llm_idle_ttl_s == 120
    # Costs live in the CATALOG since plan 21 (design §4.1); this map is only the
    # board-side override, so it must ship empty — a stale default here would
    # silently outrank the measured figure for whatever model the slot holds.
    assert jetson.model_cost_mb == {}

    mac = Settings(profile="mac", data_dir=Path("/tmp/pl"))
    assert mac.gpu_concurrency == 3
    assert mac.llm_managed is False            # host-native llama-server (make llama-mac), reused not spawned
    assert mac.llm_idle_ttl_s is None          # 32 GB: never idle-unload

    cloud = Settings(profile="cloud", data_dir=Path("/tmp/pl"))
    assert cloud.gpu_concurrency == 4
    assert cloud.llm_managed is False           # remote vLLM, not supervised


def test_conveyor_env_override():
    s = Settings(profile="jetson", data_dir=Path("/tmp/pl"), gpu_concurrency=2)
    assert s.gpu_concurrency == 2


def test_llm_health_url_uses_port():
    s = Settings(profile="jetson", data_dir=Path("/tmp/pl"))
    # jetson's supervised llama-server listens on :8080 inside its own container
    # network (compose.jetson.yaml); only mac moves off it, to :8088.
    assert s.llm_health_url == "http://localhost:8080/health"


def test_an_unreadable_require_login_value_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("IVMS777_REQUIRE_LOGIN", "maybe")

    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path)


@pytest.mark.parametrize(("profile", "context"), [
    pytest.param("jetson", 4096, id="jetson"),
    pytest.param("mac", 32768, id="mac"),
    pytest.param("cloud", None, id="cloud"),
])
def test_each_profile_has_its_text_server_context(monkeypatch, profile, context):
    monkeypatch.delenv("IVMS777_LLM_CTX", raising=False)

    assert Settings(profile=profile).llm_ctx == context
