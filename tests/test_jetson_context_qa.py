"""TECH-80 — the Jetson text server serves a 4096-token context (design §3.1)."""

import pytest

from config import Settings
from modelsvc.llm_process import build_llm_process

JETSON_CONTEXT = 4096
MAC_CONTEXT = 32768


@pytest.fixture(autouse=True)
def no_context_override(monkeypatch):
    monkeypatch.delenv("IVMS777_LLM_CTX", raising=False)


def test_the_jetson_profile_defaults_to_a_4096_context_and_others_keep_theirs():
    assert Settings(profile="jetson").llm_ctx == JETSON_CONTEXT
    assert Settings(profile="mac").llm_ctx == MAC_CONTEXT
    assert Settings(profile="cloud").llm_ctx is None


def test_the_supervised_jetson_llama_server_runs_with_a_4096_context():
    command = build_llm_process(Settings(profile="jetson"))._cmd

    assert command[command.index("-c") + 1] == str(JETSON_CONTEXT)
