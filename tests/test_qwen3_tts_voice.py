"""The Qwen3-TTS 0.6B Base voice-copy trial child (design §11.1, PLAN S7, V9).

Fakes only: a fake `Qwen3TTSModel`, pickle in place of `torch.save` / `torch.load`, and fake
`qwen_tts`, `torch` and `huggingface_hub` modules. Nothing here imports torch or loads a
model.
"""

import ast
import hashlib
import pickle
import sys
import types
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from audio import qwen3_tts_voice
from audio.qwen3_tts_voice import Qwen3TTSVoice, check_references, pick_blob
from storage.wav import decode_wav, encode_wav

REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
VERSION = "0.1.1"
RATE = 24000
WORDS = "Morning light slid across the table."
BF16 = "bfloat16"


class FakeTensor:
    """What `.detach().cpu()` is called on; equal by value, so pickle round-trips compare."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def __eq__(self, other):
        return isinstance(other, FakeTensor) and np.array_equal(self.values, other.values)


@dataclass
class FakeItem:
    """The fields of the package's `VoiceClonePromptItem` (`qwen3_tts_model.py:40-51`)."""

    ref_code: object
    ref_spk_embedding: object
    x_vector_only_mode: bool
    icl_mode: bool
    ref_text: str | None = None


class FakeQwen:
    def __init__(self, sample_rate=RATE):
        self.model = types.SimpleNamespace(speech_tokenizer=types.SimpleNamespace(
            get_output_sample_rate=lambda: sample_rate))
        self.sample_rate = sample_rate
        self.built: list[dict] = []
        self.calls: list[dict] = []

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False):
        wav, sr = ref_audio
        self.built.append({"wav": wav, "sr": sr, "ref_text": ref_text,
                           "x_vector_only_mode": x_vector_only_mode})
        # The clip's first samples stand for its codes, so a prompt names its clip.
        return [FakeItem(ref_code=FakeTensor(wav[:4]), ref_spk_embedding=FakeTensor([sr]),
                         x_vector_only_mode=x_vector_only_mode,
                         icl_mode=not x_vector_only_mode, ref_text=ref_text)]

    def generate_voice_clone(self, text, language=None, **kwargs):
        self.calls.append({"text": text, "language": language, **kwargs})
        # 10 samples per character, so the output length is checkable.
        return [np.full(len(text) * 10, 0.1, dtype=np.float32)], self.sample_rate


def clip(level: float) -> bytes:
    return encode_wav(np.full(200, level, dtype=np.float32), 16000)


def ref(audio: bytes, conditioning=None, transcript=WORDS) -> dict:
    return {
        "audio": audio, "sha256": hashlib.sha256(audio).hexdigest(), "language": "en",
        "transcript": transcript, "conditioning": conditioning or [],
    }


def child(tts=None, version=VERSION, load=pickle.loads) -> Qwen3TTSVoice:
    return Qwen3TTSVoice.loaded(
        tts or FakeQwen(), REVISION, save=pickle.dumps, load=load, prompt=FakeItem,
        tensors_ok=lambda code, embedding: isinstance(code, FakeTensor)
        and isinstance(embedding, FakeTensor),
        version=version)


def blob_for(audio: bytes, *, version=VERSION, transcript=WORDS) -> bytes:
    """A real built blob of `audio`, as a child with qwen-tts `version` made it."""
    reply = child(version=version).speak("Hi.", "t", references={
        "t": ref(audio, transcript=transcript)})
    return reply["conditioning"]["t"]["blob"]


@pytest.fixture
def fake_qwen_tts(monkeypatch):
    """Fake `qwen_tts` and `torch` modules and a fixed version, so `__init__` runs with no
    torch."""
    calls = []

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((path, kwargs))
            return FakeQwen()

    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(
        Qwen3TTSModel=FakeQwen3TTSModel, VoiceClonePromptItem=FakeItem))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16=BF16))
    monkeypatch.setattr(qwen3_tts_voice, "_qwen_tts_version", lambda: VERSION)
    return calls


class LocalEntryNotFoundError(Exception):
    """Stands in for `huggingface_hub.errors.LocalEntryNotFoundError`: the Hub client
    is in the `models` extra only, and a core-only test run must not need it."""


def snapshot_at(monkeypatch, folder: str | None):
    calls = []

    def snapshot_download(repo, revision=None, local_files_only=False):
        calls.append((repo, revision, local_files_only))
        if folder is None:
            raise LocalEntryNotFoundError("not cached")
        return f"/hf/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/{folder}"

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.LocalEntryNotFoundError = LocalEntryNotFoundError
    hub.errors = errors
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return calls


def test_cpu_is_refused_before_anything_loads(monkeypatch, fake_qwen_tts):
    downloads = snapshot_at(monkeypatch, REVISION)
    with pytest.raises(RuntimeError, match="cuda only"):
        Qwen3TTSVoice(REPO, "cpu", REVISION)
    assert downloads == []
    assert fake_qwen_tts == []


def test_missing_weights_name_the_fix(monkeypatch, fake_qwen_tts):
    snapshot_at(monkeypatch, None)
    with pytest.raises(RuntimeError) as raised:
        Qwen3TTSVoice(REPO, "cuda", REVISION)
    message = str(raised.value)
    assert REVISION in message and "make run-jetson" in message
    assert fake_qwen_tts == []


def test_a_snapshot_of_another_revision_is_refused(monkeypatch, fake_qwen_tts):
    snapshot_at(monkeypatch, "0" * 40)
    with pytest.raises(RuntimeError, match="not the pinned revision"):
        Qwen3TTSVoice(REPO, "cuda", REVISION)
    assert fake_qwen_tts == []


def test_it_loads_the_pinned_local_snapshot_in_bfloat16(monkeypatch, fake_qwen_tts):
    downloads = snapshot_at(monkeypatch, REVISION)
    voice = Qwen3TTSVoice(REPO, "cuda:0", REVISION)
    assert downloads == [(REPO, REVISION, True)]
    assert fake_qwen_tts == [(
        f"/hf/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/{REVISION}",
        {"device_map": "cuda:0", "dtype": BF16},
    )]
    assert (voice.revision, voice.sample_rate) == (REVISION, RATE)


def test_a_stored_blob_is_read_tensor_only(monkeypatch):
    loads = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        load=lambda source, **kwargs: loads.append((source.read(), kwargs))))
    qwen3_tts_voice._torch_load(b"blob")
    assert loads == [(b"blob", {"map_location": "cpu", "weights_only": True})]


def test_warm_is_one_short_call_that_needs_no_words():
    tts = FakeQwen()
    child(tts).warm()
    [call] = tts.calls
    wav, sr = call.pop("ref_audio")
    assert call == {"text": "Ready.", "language": "English", "x_vector_only_mode": True,
                    "max_new_tokens": 64}
    assert sr == RATE and wav.size == RATE and np.abs(wav).max() > 0


@pytest.mark.parametrize("transcript", [None, "  "])
def test_a_take_without_words_is_refused_and_nothing_hears_it(transcript):
    tts = FakeQwen()
    with pytest.raises(ValueError, match="no heard words"):
        child(tts).speak("Hi.", "t", references={"t": ref(clip(0.2), transcript=transcript)})
    assert (tts.built, tts.calls) == ([], [])


@pytest.mark.parametrize(("extra", "reason"), [
    ({"adapter": {"blob": b"x", "sha256": "ab"}}, "this voice child was built without LoRA"),
    ({"use_clip": False}, "this voice child speaks only from the take's clip"),
    ({"controls": {"cfg_value": 2.0}}, "this voice child takes no generation settings"),
])
def test_what_the_child_cannot_honour_is_refused_with_the_reason(extra, reason):
    tts = FakeQwen()
    with pytest.raises(ValueError, match=reason):
        child(tts).speak("Hi.", "t", references={"t": ref(clip(0.2)) | extra})
    assert (tts.built, tts.calls) == ([], [])


def test_the_clip_and_its_words_reach_the_package():
    tts = FakeQwen()
    audio = clip(0.2)
    child(tts).speak("Hi.", "t", references={"t": ref(audio)})
    [built] = tts.built
    samples, rate = decode_wav(audio)
    assert isinstance(built["wav"], np.ndarray)
    assert np.array_equal(built["wav"], samples) and built["sr"] == rate
    assert (built["ref_text"], built["x_vector_only_mode"]) == (WORDS, False)


def test_built_then_restored():
    audio = clip(0.2)
    tts = FakeQwen()
    first = child(tts).speak("Hello there.", "saved:1", references={"saved:1": ref(audio)})
    built = first["conditioning"]["saved:1"]
    assert (built["state"], built["reason"]) == ("built", "no stored conditioning")
    assert (built["model"], built["revision"]) == ("qwen3-tts-0.6b-base", REVISION)
    assert isinstance(built["blob"], bytes)

    stored = [{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": built["blob"]}]
    again = FakeQwen()
    second = child(again).speak("Hello there.", "saved:1",
                                references={"saved:1": ref(audio, stored)})
    restored = second["conditioning"]["saved:1"]
    assert (restored["state"], restored["blob"], restored["reason"]) == ("restored", None, None)
    assert again.built == []
    assert again.calls[0]["voice_clone_prompt"] == tts.calls[0]["voice_clone_prompt"]


@pytest.mark.parametrize(("stored", "reason"), [
    ([{"model": "qwen3-tts-0.6b-base", "revision": "1" * 40, "blob": b"x"}],
     "stored for another revision"),
    ([{"model": "omnivoice", "revision": REVISION, "blob": b"x"}], "no stored conditioning"),
    ([{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": "OLD_VERSION"}],
     "qwen-tts version changed"),
    ([{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": "OTHER_CLIP"}],
     "clip changed"),
    ([{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": "OTHER_WORDS"}],
     "transcript changed"),
    ([{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": b"not a pickle"}],
     "stored conditioning is invalid"),
    ([{"model": "qwen3-tts-0.6b-base", "revision": REVISION,
       "blob": pickle.dumps({"format": 1, "model": "qwen3-tts-0.6b-base"})}],
     "stored conditioning is invalid"),
])
def test_a_stale_blob_is_rebuilt_with_its_reason(stored, reason):
    audio = clip(0.2)
    stand_ins = {"OLD_VERSION": lambda: blob_for(audio, version="0.1.0"),
                 "OTHER_CLIP": lambda: blob_for(clip(0.5)),
                 "OTHER_WORDS": lambda: blob_for(audio, transcript="Other words.")}
    if stored[0]["blob"] in stand_ins:
        stored[0]["blob"] = stand_ins[stored[0]["blob"]]()
    tts = FakeQwen()
    reply = child(tts).speak("Hi.", "t", references={"t": ref(audio, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", reason)
    samples, rate = decode_wav(audio)
    assert pickle.loads(entry["blob"]) == {
        "format": 1, "model": "qwen3-tts-0.6b-base", "revision": REVISION,
        "qwen_tts": VERSION, "sha256": hashlib.sha256(audio).hexdigest(),
        "transcript": WORDS, "ref_code": FakeTensor(samples[:4]),
        "ref_spk_embedding": FakeTensor([rate]), "ref_text": WORDS,
    }
    assert len(tts.built) == 1


def test_a_blob_the_tensor_only_load_refuses_is_rebuilt_not_run():
    def refusing_load(blob):
        raise pickle.UnpicklingError("Weights only load failed")

    audio = clip(0.2)
    stored = [{"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": blob_for(audio)}]
    tts = FakeQwen()
    reply = child(tts, load=refusing_load).speak("Hi.", "t",
                                                 references={"t": ref(audio, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", "stored conditioning is invalid")
    assert len(tts.built) == 1


@pytest.mark.parametrize("field", ["ref_code", "ref_spk_embedding"])
@pytest.mark.parametrize("plain", ["invalid non-tensor", [[1, 2]], {"codes": 1}])
def test_a_blob_of_plain_values_in_place_of_a_tensor_is_rebuilt(field, plain):
    audio = clip(0.2)
    payload = pickle.loads(blob_for(audio)) | {field: plain}
    stored = [{"model": "qwen3-tts-0.6b-base", "revision": REVISION,
               "blob": pickle.dumps(payload)}]
    tts = FakeQwen()
    reply = child(tts).speak("Hi.", "t", references={"t": ref(audio, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", "stored conditioning is invalid")
    assert tts.calls[0]["voice_clone_prompt"][0].ref_code == FakeTensor(decode_wav(audio)[0][:4])


class FakeTorchTensor:
    def __init__(self, dims: int, floating: bool):
        self._dims = dims
        self._floating = floating

    def dim(self):
        return self._dims

    def is_floating_point(self):
        return self._floating


@pytest.mark.parametrize(("code", "embedding", "ok"), [
    (FakeTorchTensor(2, False), FakeTorchTensor(1, True), True),
    (FakeTorchTensor(1, False), FakeTorchTensor(1, True), False),
    (FakeTorchTensor(2, True), FakeTorchTensor(1, True), False),
    (FakeTorchTensor(2, False), FakeTorchTensor(2, True), False),
    (FakeTorchTensor(2, False), FakeTorchTensor(1, False), False),
    ([[1, 2]], FakeTorchTensor(1, True), False),
    (FakeTorchTensor(2, False), [0.5], False),
])
def test_the_production_tensor_check_wants_integer_codes_and_a_float_embedding(
        monkeypatch, code, embedding, ok):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=FakeTorchTensor))
    assert qwen3_tts_voice._are_prompt_tensors(code, embedding) is ok


def test_pick_blob_takes_the_newest_match():
    stored = [
        {"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": b"old"},
        {"model": "qwen3-tts-0.6b-base", "revision": "1" * 40, "blob": b"other"},
        {"model": "qwen3-tts-0.6b-base", "revision": REVISION, "blob": b"new"},
    ]
    assert pick_blob(ref(b"c", stored), REVISION) == (b"new", None)


@pytest.mark.parametrize(("language", "expected"), [
    ("en", "English"), ("ru", "Russian"), (None, "Auto"),
])
def test_the_target_language_reaches_generate(language, expected):
    tts = FakeQwen()
    child(tts).speak("One. Two.", "a", segments=["One.", "Two."], voices=[None, "b"],
                     references={"a": ref(clip(0.2)), "b": ref(clip(0.5))},
                     language=language)
    assert [call["language"] for call in tts.calls] == [expected, expected]


def test_an_unsupported_language_is_refused_before_anything_runs():
    tts = FakeQwen()
    with pytest.raises(ValueError, match="'de'"):
        child(tts).speak("Hallo.", "t", references={"t": ref(clip(0.2))}, language="de")
    assert (tts.built, tts.calls) == ([], [])


def test_each_passage_speaks_with_its_own_tokens_prompt():
    tts = FakeQwen()
    one, two = clip(0.2), clip(0.5)
    reply = child(tts).speak(
        "One. Two. Three.", "saved:1", segments=["One.", "Two.", "Three."],
        voices=[None, "saved:2", None], references={"saved:1": ref(one), "saved:2": ref(two)},
    )
    first_sample = {round(float(decode_wav(audio)[0][0]), 3): name
                    for name, audio in (("one", one), ("two", two))}
    used = [(call["text"],
             first_sample[round(float(call["voice_clone_prompt"][0].ref_code.values[0]), 3)])
            for call in tts.calls]
    assert used == [("One.", "one"), ("Two.", "two"), ("Three.", "one")]
    assert set(reply["conditioning"]) == {"saved:1", "saved:2"}
    assert len(tts.built) == 2


def test_segments_are_monotonic():
    reply = child().speak("One. Two two. Three three three.", "a",
                          segments=["One.", "Two two.", "Three three three."],
                          voices=[None, "b", None],
                          references={"a": ref(clip(0.2)), "b": ref(clip(0.5))})
    times = [(s["start"], s["end"]) for s in reply["segments"]]
    assert len(times) == 3
    assert all(start < end for start, end in times)
    assert all(prev_end <= start for (_s, prev_end), (start, _e) in pairwise(times))


def test_a_1200_character_run_is_spoken_in_pieces_of_at_most_500_characters():
    tts = FakeQwen()
    text = ("We drove along the coast in the rain. " * 32)[:1200]
    assert len(text) == 1200
    reply = child(tts).speak(text, "t", references={"t": ref(clip(0.2))})
    pieces = [call["text"] for call in tts.calls]
    assert len(pieces) > 1
    assert all(len(piece) <= 500 for piece in pieces)
    # The pieces join with no gap: the audio is exactly the pieces' samples.
    samples, _rate = decode_wav(reply["audio"])
    assert samples.size == sum(len(piece) * 10 for piece in pieces)


def test_an_unknown_token_is_refused():
    references = {"saved:1": ref(clip(0.2))}
    with pytest.raises(ValueError, match="saved:2"):
        child().speak("Hi.", "saved:2", references=references)
    with pytest.raises(ValueError, match="saved:9"):
        child().speak("A. B.", "saved:1", segments=["A.", "B."], voices=[None, "saved:9"],
                      references=references)
    with pytest.raises(ValueError, match="no references"):
        child().speak("Hi.", "af_heart")


def test_check_references_lists_each_used_token_once():
    assert check_references("a", [None, "b", "a", ""], {"a": {}, "b": {}}) == ["a", "b"]


def test_the_reply_names_the_key_and_commit():
    reply = child(FakeQwen(sample_rate=22050)).speak(
        "One. Two.", "t", segments=["One.", "Two."], references={"t": ref(clip(0.2))})
    assert set(reply) == {"audio", "sample_rate", "model", "revision", "segments",
                          "conditioning", "adapters"}
    assert (reply["model"], reply["revision"]) == ("qwen3-tts-0.6b-base", REVISION)
    assert [s["text"] for s in reply["segments"]] == ["One.", "Two."]
    assert set(reply["conditioning"]["t"]) == {"state", "model", "revision", "reason", "blob"}
    assert reply["adapters"] == {"t": {"state": "none", "sha256": None}}
    assert reply["sample_rate"] == 22050
    assert reply["audio"][:4] == b"RIFF" and decode_wav(reply["audio"])[1] == 22050


def _top_level_imports(node) -> list[str]:
    """Modules imported at import time — everything outside a function body."""
    names: list[str] = []
    for child_node in ast.iter_child_nodes(node):
        if isinstance(child_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child_node, ast.Import):
            names += [alias.name for alias in child_node.names]
        elif isinstance(child_node, ast.ImportFrom):
            names.append(child_node.module or "")
        else:
            names += _top_level_imports(child_node)
    return names


def test_the_module_imports_no_torch_or_qwen_tts_at_module_scope():
    tree = ast.parse(Path(qwen3_tts_voice.__file__).read_text(encoding="utf-8"))
    roots = {name.split(".")[0] for name in _top_level_imports(tree)}
    assert not roots & {"torch", "torchaudio", "qwen_tts", "huggingface_hub", "transformers",
                        "librosa"}
