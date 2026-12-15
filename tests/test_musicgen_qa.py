"""TECH-83 — every MusicGen call stays inside the model's declared position limit
(design §5.1, §11.1).

Fakes only: fake `torch` and `transformers` modules and a fake model that records how
many lead-in frames and new steps each call asks for. Nothing here imports torch or
loads a model.
"""

import contextlib
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from audio.musicgen import MusicGen
from storage.wav import decode_wav

REPO = "facebook/musicgen-small"
DEVICE = "cuda"
SAMPLE_RATE = 32000
FRAME_RATE = 50
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
SMALL_LIMIT = 2048
SMALL_CODEBOOKS = 4
SEED = 7

MEMORY_0_SECTIONS = [
    {"brief": "warm piano opening", "seconds": 43.911},
    {"brief": "strings lift", "seconds": 44.959},
    {"brief": "a quiet turn", "seconds": 46.13},
    {"brief": "full close", "seconds": 45.0},
]


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerateCall:
    lead_in_frames: int
    max_new_tokens: int


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def __getitem__(self, index: int) -> "FakeTensor":
        return FakeTensor(self._values[index])

    def to(self, dtype: object) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._values.copy()


class FakeFeatures(dict):
    def to(self, device: str) -> "FakeFeatures":
        return self


class FakeProcessor:
    def __call__(self, **kwargs: object) -> FakeFeatures:
        features = FakeFeatures(input_ids=np.ones((1, 4), dtype=np.int64),
                                attention_mask=np.ones((1, 4), dtype=np.int64))
        audio = kwargs.get("audio")
        if audio is not None:
            samples = np.asarray(audio, dtype=np.float32)
            features["input_values"] = samples[None, None, :]
            features["padding_mask"] = np.ones((1, samples.shape[-1]), dtype=np.int64)
        return features


class FakeMusicgenModel:
    """Returns the prompt frames followed by the new frames, like MusicGen's
    continuation, and records each call."""

    def __init__(self, limit: int, codebooks: int) -> None:
        self.config = types.SimpleNamespace(
            audio_encoder=types.SimpleNamespace(sampling_rate=SAMPLE_RATE,
                                                frame_rate=FRAME_RATE),
            decoder=types.SimpleNamespace(max_position_embeddings=limit,
                                          num_codebooks=codebooks),
        )
        self.calls: list[GenerateCall] = []

    def to(self, device: str) -> "FakeMusicgenModel":
        return self

    def eval(self) -> "FakeMusicgenModel":
        return self

    def generate(self, **kwargs: object) -> FakeTensor:
        prompt = kwargs.get("input_values")
        prompt_samples = 0 if prompt is None else np.asarray(prompt).shape[-1]
        lead_in = -(-prompt_samples // SAMPLES_PER_FRAME)
        new = int(kwargs["max_new_tokens"])  # type: ignore[call-overload]
        self.calls.append(GenerateCall(lead_in_frames=lead_in, max_new_tokens=new))
        samples = (lead_in + new) * SAMPLES_PER_FRAME
        return FakeTensor(np.full((1, 1, samples), 0.1, dtype=np.float32))


@pytest.fixture
def make_musicgen(monkeypatch):
    def make(limit: int = SMALL_LIMIT,
             codebooks: int = SMALL_CODEBOOKS) -> tuple[MusicGen, FakeMusicgenModel]:
        model = FakeMusicgenModel(limit, codebooks)
        processor = FakeProcessor()
        transformers = types.ModuleType("transformers")
        transformers.AutoProcessor = types.SimpleNamespace(
            from_pretrained=lambda repo: processor)
        transformers.MusicgenForConditionalGeneration = types.SimpleNamespace(
            from_pretrained=lambda repo: model)
        torch = types.SimpleNamespace(manual_seed=lambda seed: None,
                                      no_grad=contextlib.nullcontext,
                                      float32="float32")
        monkeypatch.setitem(sys.modules, "transformers", transformers)
        monkeypatch.setitem(sys.modules, "torch", torch)
        return MusicGen(REPO, DEVICE), model

    return make


def assert_inside_limit(calls: list[GenerateCall], limit: int, codebooks: int) -> None:
    over = [call for call in calls
            if call.max_new_tokens > limit - (1 + call.lead_in_frames + codebooks)]
    assert not over, f"calls past the position limit {limit}: {over}"


def test_memory_0_score_stays_inside_the_position_limit(make_musicgen):
    musicgen, model = make_musicgen()

    result = musicgen.music(sections=MEMORY_0_SECTIONS, seed=SEED)

    assert_inside_limit(model.calls, SMALL_LIMIT, SMALL_CODEBOOKS)
    assert len(model.calls) == 4
    assert len(result["segments"]) == 4
    samples, rate = decode_wav(result["audio"])
    assert rate == SAMPLE_RATE
    assert samples.shape[-1] > 0


def test_a_lead_in_of_part_of_a_frame_counts_as_a_whole_frame(make_musicgen):
    musicgen, model = make_musicgen()
    sections = [{"brief": "open", "seconds": 40.0}, {"brief": "short", "seconds": 1.0},
                {"brief": "close", "seconds": 40.0}]

    musicgen.music(sections=sections, seed=SEED)

    assert len(model.calls) == 3
    assert model.calls[2].lead_in_frames == 68
    assert_inside_limit(model.calls, SMALL_LIMIT, SMALL_CODEBOOKS)


def test_a_smaller_declared_limit_is_respected(make_musicgen):
    limit = 1024
    musicgen, model = make_musicgen(limit=limit)

    result = musicgen.music(sections=MEMORY_0_SECTIONS, seed=SEED)

    assert_inside_limit(model.calls, limit, SMALL_CODEBOOKS)
    assert len(model.calls) == 4
    assert len(result["segments"]) == 4


def test_the_codebook_margin_follows_the_declared_codebook_count(make_musicgen):
    codebooks = 8
    musicgen, model = make_musicgen(codebooks=codebooks)
    sections = [{"brief": "open", "seconds": 40.0}, {"brief": "close", "seconds": 40.0}]

    musicgen.music(sections=sections, seed=SEED)

    assert len(model.calls) == 2
    assert_inside_limit(model.calls, SMALL_LIMIT, codebooks)


def test_sections_that_fit_keep_their_length_and_only_a_long_one_is_held(make_musicgen):
    musicgen, model = make_musicgen()
    sections = [{"brief": "open", "seconds": 40.0}, {"brief": "turn", "seconds": 30.0},
                {"brief": "close", "seconds": 40.0}]

    musicgen.music(sections=sections, seed=SEED)

    assert [call.max_new_tokens for call in model.calls] == [2000, 1500, 1943]


def test_sections_next_to_the_budget_are_held_only_above_it(make_musicgen):
    musicgen, model = make_musicgen()
    sections = [{"brief": "open", "seconds": 40.0}, {"brief": "under", "seconds": 38.5},
                {"brief": "over", "seconds": 39.0}]

    musicgen.music(sections=sections, seed=SEED)

    assert [call.max_new_tokens for call in model.calls] == [2000, 1925, 1943]
