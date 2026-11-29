"""The OmniVoice voice-copy child of the Jetson (design §5.1, §11.1).

Fakes only: a fake model, pickle in place of `torch.save` / `torch.load`, and fake
`omnivoice`, `torch` and `huggingface_hub` modules. Nothing here imports torch or loads a
model.
"""

import ast
import hashlib
import pickle
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from audio import omnivoice_voice
from audio.omnivoice_voice import (
    REQUIRED_FILES,
    OmniVoiceVoice,
    check_references,
    missing_files,
    payload_mismatch,
)
from storage.wav import decode_wav, encode_wav

REPO = "k2-fsa/OmniVoice"
REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
VERSION = "0.2.1"
WORDS = "Morning light slid across the table."


class FakeTokens:
    """The `(C, T)` audio-token tensor of a prompt: `detach().cpu()` is itself."""

    def __init__(self, clip_sha: str):
        self.clip_sha = clip_sha

    def detach(self):
        return self

    def cpu(self):
        return self

    def __eq__(self, other):
        return isinstance(other, FakeTokens) and other.clip_sha == self.clip_sha


@dataclass
class FakePrompt:
    ref_audio_tokens: object
    ref_text: str
    ref_rms: float


class FakeModel:
    def __init__(self, sampling_rate=24000):
        self.sampling_rate = sampling_rate
        self.prompts: list[dict] = []
        self.calls: list[dict] = []

    def create_voice_clone_prompt(self, ref_audio, ref_text=None):
        samples, rate = ref_audio
        self.prompts.append({"samples": np.asarray(samples), "rate": rate, "ref_text": ref_text})
        sha = hashlib.sha256(np.asarray(samples).tobytes()).hexdigest()
        return FakePrompt(FakeTokens(sha), f"{ref_text}!", 0.2)

    def generate(self, text, language=None, voice_clone_prompt=None):
        self.calls.append({"text": text, "language": language, "prompt": voice_clone_prompt})
        # 10 samples per character, so the output length is checkable.
        return [np.full(len(text) * 10, 0.1, dtype=np.float32)]


def clip_wav(seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    return encode_wav(rng.uniform(-0.5, 0.5, 4800).astype(np.float32), 48000)


def ref(clip: bytes, conditioning=None, transcript=WORDS) -> dict:
    return {
        "audio": clip, "sha256": hashlib.sha256(clip).hexdigest(), "language": "en",
        "transcript": transcript, "conditioning": conditioning or [],
    }


def child(model=None, version=VERSION, load=pickle.loads) -> OmniVoiceVoice:
    return OmniVoiceVoice.loaded(model or FakeModel(), REVISION, save=pickle.dumps, load=load,
                                 prompt=FakePrompt,
                                 tokens_ok=lambda value: isinstance(value, FakeTokens),
                                 version=version)


def blob_for(clip: bytes, *, version=VERSION, transcript=WORDS) -> bytes:
    """A real built blob of `clip`, as a child with omnivoice `version` made it."""
    reply = child(version=version).speak("Hi.", "t",
                                         references={"t": ref(clip, transcript=transcript)})
    return reply["conditioning"]["t"]["blob"]


class LocalEntryNotFoundError(Exception):
    """Stands in for `huggingface_hub.errors.LocalEntryNotFoundError`: the Hub client
    is in the `models` extra only, and a core-only test run must not need it."""


@pytest.fixture
def fake_package(monkeypatch):
    """Fake `omnivoice` and `torch` modules and a fixed version, so `__init__` runs."""
    calls = []

    class FakeOmniVoice:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((path, kwargs))
            return FakeModel()

    module = types.ModuleType("omnivoice.models.omnivoice")
    module.OmniVoice = FakeOmniVoice
    module.VoiceClonePrompt = FakePrompt
    monkeypatch.setitem(sys.modules, "omnivoice", types.ModuleType("omnivoice"))
    monkeypatch.setitem(sys.modules, "omnivoice.models", types.ModuleType("omnivoice.models"))
    monkeypatch.setitem(sys.modules, "omnivoice.models.omnivoice", module)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="float16"))
    monkeypatch.setattr(omnivoice_voice, "_omnivoice_version", lambda: VERSION)
    return calls


def snapshot_at(monkeypatch, tmp_path: Path, folder: str | None,
                files=REQUIRED_FILES) -> list:
    """A fake Hub cache whose snapshot `folder` holds `files`; `None` is not cached."""
    calls = []
    snapshot = tmp_path / "snapshots" / (folder or "absent")
    for name in files:
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_bytes(b"x")

    def snapshot_download(repo, revision=None, local_files_only=False):
        calls.append((repo, revision, local_files_only))
        if folder is None:
            raise LocalEntryNotFoundError("not cached")
        return str(snapshot)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.LocalEntryNotFoundError = LocalEntryNotFoundError
    hub.errors = errors
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return calls


@pytest.mark.parametrize("device", ["cpu", "mps", None])
def test_a_device_other_than_cuda_is_refused(monkeypatch, tmp_path, fake_package, device):
    downloads = snapshot_at(monkeypatch, tmp_path, REVISION)
    with pytest.raises(RuntimeError, match="cuda only"):
        OmniVoiceVoice(REPO, device, REVISION)
    assert downloads == [] and fake_package == []


def test_it_loads_the_pinned_local_snapshot_in_float16(monkeypatch, tmp_path, fake_package):
    downloads = snapshot_at(monkeypatch, tmp_path, REVISION)
    voice = OmniVoiceVoice(REPO, "cuda:0", REVISION)
    assert downloads == [(REPO, REVISION, True)]
    assert fake_package == [(str(tmp_path / "snapshots" / REVISION),
                             {"device_map": "cuda:0", "dtype": "float16"})]
    assert (voice.revision, voice.sample_rate) == (REVISION, 24000)


def test_missing_weights_name_the_fix(monkeypatch, tmp_path, fake_package):
    snapshot_at(monkeypatch, tmp_path, None)
    with pytest.raises(RuntimeError) as raised:
        OmniVoiceVoice(REPO, "cuda", REVISION)
    assert REVISION in str(raised.value) and "make run-jetson" in str(raised.value)
    assert fake_package == []


def test_a_snapshot_of_another_revision_is_refused(monkeypatch, tmp_path, fake_package):
    snapshot_at(monkeypatch, tmp_path, "0" * 40)
    with pytest.raises(RuntimeError, match="not the pinned revision"):
        OmniVoiceVoice(REPO, "cuda", REVISION)
    assert fake_package == []


@pytest.mark.parametrize("absent", REQUIRED_FILES)
def test_a_snapshot_without_a_required_file_is_refused_before_the_package_loads(
        monkeypatch, tmp_path, fake_package, absent):
    downloads = snapshot_at(monkeypatch, tmp_path, REVISION,
                            files=[name for name in REQUIRED_FILES if name != absent])
    with pytest.raises(RuntimeError, match=absent):
        OmniVoiceVoice(REPO, "cuda", REVISION)
    assert fake_package == []
    assert downloads == [(REPO, REVISION, True)]


def test_the_audio_tokenizer_files_are_required():
    assert {"audio_tokenizer/config.json", "audio_tokenizer/model.safetensors",
            "audio_tokenizer/preprocessor_config.json"} <= set(REQUIRED_FILES)


def test_missing_files_lists_what_the_folder_lacks(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    assert missing_files(tmp_path) == [name for name in REQUIRED_FILES if name != "config.json"]


def test_warm_is_one_short_call_with_no_reference():
    model = FakeModel()
    child(model).warm()
    assert model.calls == [{"text": "Ready.", "language": "en", "prompt": None}]


def test_built_then_restored_in_a_fresh_child():
    model = FakeModel()
    clip = clip_wav()
    first = child(model).speak("Hello there.", "saved:1", references={"saved:1": ref(clip)})
    built = first["conditioning"]["saved:1"]
    assert (built["state"], built["reason"]) == ("built", "no stored conditioning")
    assert (built["model"], built["revision"]) == ("omnivoice", REVISION)
    # The take's samples and its heard words reached the package; no file path did.
    samples, rate = decode_wav(clip)
    assert rate == 48000 and model.prompts[0]["rate"] == 48000
    np.testing.assert_array_equal(model.prompts[0]["samples"], samples)
    assert model.prompts[0]["ref_text"] == WORDS

    stored = [{"model": "omnivoice", "revision": REVISION, "blob": built["blob"]}]
    again = FakeModel()
    second = child(again).speak("Hello there.", "saved:1",
                                references={"saved:1": ref(clip, stored)})
    restored = second["conditioning"]["saved:1"]
    assert (restored["state"], restored["blob"], restored["reason"]) == ("restored", None, None)
    assert again.prompts == []
    assert again.calls[0]["prompt"] == model.calls[0]["prompt"]


def test_the_blob_holds_plain_fields_only():
    clip = clip_wav()
    payload = pickle.loads(blob_for(clip))
    assert set(payload) == {"format", "model", "revision", "omnivoice", "sha256", "transcript",
                            "ref_audio_tokens", "ref_text", "ref_rms"}
    assert (payload["model"], payload["revision"], payload["omnivoice"]) == (
        "omnivoice", REVISION, VERSION)
    assert payload["sha256"] == hashlib.sha256(clip).hexdigest()
    assert (payload["transcript"], payload["ref_text"], payload["ref_rms"]) == (
        WORDS, f"{WORDS}!", 0.2)


def test_a_blob_the_tensor_only_reader_refuses_is_rebuilt_not_run():
    def refuse(_blob):
        raise pickle.UnpicklingError("weights_only load failed")

    clip = clip_wav()
    stored = [{"model": "omnivoice", "revision": REVISION, "blob": blob_for(clip)}]
    model = FakeModel()
    reply = child(model, load=refuse).speak("Hi.", "t", references={"t": ref(clip, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", "stored conditioning is invalid")
    assert len(model.prompts) == 1


@pytest.mark.parametrize("tokens", ["invalid non-tensor", [[1, 2]], {"codes": 1}])
def test_a_blob_of_plain_values_in_place_of_the_tokens_is_rebuilt(tokens):
    clip = clip_wav()
    payload = pickle.loads(blob_for(clip)) | {"ref_audio_tokens": tokens}
    stored = [{"model": "omnivoice", "revision": REVISION, "blob": pickle.dumps(payload)}]
    model = FakeModel()
    reply = child(model).speak("Hi.", "t", references={"t": ref(clip, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", "stored conditioning is invalid")
    assert model.calls[0]["prompt"].ref_audio_tokens == FakeTokens(
        hashlib.sha256(decode_wav(clip)[0].tobytes()).hexdigest())


def test_the_production_reader_is_tensor_only(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        load=lambda buffer, **kwargs: calls.append((buffer.read(), kwargs))))
    omnivoice_voice._torch_load(b"blob")
    assert calls == [(b"blob", {"map_location": "cpu", "weights_only": True})]


@pytest.mark.parametrize(("stored", "reason"), [
    ([{"model": "omnivoice", "revision": "1" * 40, "blob": b"x"}], "stored for another revision"),
    ([{"model": "voxcpm2", "revision": REVISION, "blob": b"x"}], "no stored conditioning"),
    ([{"model": "omnivoice", "revision": REVISION, "blob": "OLD_VERSION"}],
     "omnivoice version changed"),
    ([{"model": "omnivoice", "revision": REVISION, "blob": "OTHER_CLIP"}], "clip changed"),
    ([{"model": "omnivoice", "revision": REVISION, "blob": "OTHER_WORDS"}],
     "transcript changed"),
    ([{"model": "omnivoice", "revision": REVISION, "blob": b"not a pickle"}],
     "stored conditioning is invalid"),
])
def test_a_stale_blob_is_rebuilt_with_its_reason(stored, reason):
    clip = clip_wav()
    if stored[0]["blob"] == "OLD_VERSION":
        stored[0]["blob"] = blob_for(clip, version="0.2.0")
    elif stored[0]["blob"] == "OTHER_CLIP":
        stored[0]["blob"] = blob_for(clip_wav(seed=2))
    elif stored[0]["blob"] == "OTHER_WORDS":
        stored[0]["blob"] = blob_for(clip, transcript="Other words.")
    model = FakeModel()
    reply = child(model).speak("Hi.", "t", references={"t": ref(clip, stored)})
    entry = reply["conditioning"]["t"]
    assert (entry["state"], entry["reason"]) == ("built", reason)
    assert pickle.loads(entry["blob"])["sha256"] == hashlib.sha256(clip).hexdigest()
    assert len(model.prompts) == 1


def test_payload_mismatch_accepts_only_an_exact_payload():
    clip = clip_wav()
    payload = pickle.loads(blob_for(clip))
    sha = hashlib.sha256(clip).hexdigest()
    assert payload_mismatch(payload, REVISION, VERSION, sha, WORDS) is None
    assert payload_mismatch(payload | {"format": 2}, REVISION, VERSION, sha, WORDS) == (
        "stored conditioning is invalid")
    assert payload_mismatch(payload | {"ref_text": None}, REVISION, VERSION, sha, WORDS) == (
        "stored conditioning is invalid")
    assert payload_mismatch(None, REVISION, VERSION, sha, WORDS) == (
        "stored conditioning is invalid")


@pytest.mark.parametrize("transcript", [None, "", "   "])
def test_a_take_without_heard_words_is_refused(transcript):
    model = FakeModel()
    with pytest.raises(ValueError, match="no heard words"):
        child(model).speak("Hi.", "t", references={"t": ref(clip_wav(), transcript=transcript)})
    assert model.prompts == [] and model.calls == []


@pytest.mark.parametrize(("extra", "reason"), [
    ({"adapter": {"sha256": "a" * 64, "blob": b"x"}}, "built without LoRA"),
    ({"use_clip": False}, "speaks only from the take's clip"),
    ({"controls": {"cfg_value": 3.0}}, "takes no generation settings"),
])
def test_what_this_child_cannot_do_is_refused_with_its_reason(extra, reason):
    model = FakeModel()
    with pytest.raises(ValueError, match=reason):
        child(model).speak("Hi.", "t", references={"t": ref(clip_wav()) | extra})
    assert model.calls == []


def test_an_unknown_token_is_refused():
    references = {"saved:1": ref(clip_wav())}
    with pytest.raises(ValueError, match="saved:2"):
        child().speak("Hi.", "saved:2", references=references)
    with pytest.raises(ValueError, match="no references"):
        child().speak("Hi.", "af_heart")


def test_check_references_lists_each_used_token_once():
    assert check_references("a", [None, "b", "a", ""], {"a": {}, "b": {}}) == ["a", "b"]


def test_the_target_language_reaches_generate():
    model = FakeModel()
    child(model).speak("Привет.", "t", references={"t": ref(clip_wav())}, language="ru")
    assert [call["language"] for call in model.calls] == ["ru"]


def test_each_passage_speaks_with_its_own_tokens_prompt():
    model = FakeModel()
    one, two = clip_wav(1), clip_wav(2)
    reply = child(model).speak(
        "One. Two. Three.", "saved:1", segments=["One.", "Two.", "Three."],
        voices=[None, "saved:2", None],
        references={"saved:1": ref(one), "saved:2": ref(two)}, language="en")
    prompts = {token: entry for token, entry in zip(("saved:1", "saved:2"), model.prompts)}  # pragma: allowlist secret
    assert len(prompts) == 2
    used = [call["text"] for call in model.calls]
    assert used == ["One.", "Two.", "Three."]
    assert model.calls[0]["prompt"] == model.calls[2]["prompt"] != model.calls[1]["prompt"]
    assert set(reply["conditioning"]) == {"saved:1", "saved:2"}


def test_segments_are_monotonic():
    reply = child().speak("One. Two. Three.", "t", segments=["One.", "Two.", "Three."],
                          references={"t": ref(clip_wav())})
    ends = 0.0
    for segment in reply["segments"]:
        assert ends <= segment["start"] <= segment["end"]
        ends = segment["end"]


def test_a_long_run_is_spoken_in_pieces_of_at_most_500_characters():
    model = FakeModel()
    text = "We drove along the coast in the rain. " * 32
    assert len(text) >= 1200
    reply = child(model).speak(text, "t", references={"t": ref(clip_wav())})
    pieces = [call["text"] for call in model.calls]
    assert len(pieces) > 1
    assert all(len(piece) <= 500 for piece in pieces)
    # The pieces join with no gap: the audio is exactly the pieces' samples.
    samples, _rate = decode_wav(reply["audio"])
    assert samples.size == sum(len(piece) * 10 for piece in pieces)


def test_reply_shape():
    reply = child().speak("One. Two.", "t", segments=["One.", "Two."],
                          references={"t": ref(clip_wav())})
    assert set(reply) == {"audio", "sample_rate", "model", "revision", "segments",
                          "conditioning", "adapters"}
    assert (reply["model"], reply["revision"]) == ("omnivoice", REVISION)
    assert reply["sample_rate"] == 24000 and decode_wav(reply["audio"])[1] == 24000
    assert reply["adapters"] == {"t": {"state": "none", "sha256": None}}
    assert set(reply["conditioning"]["t"]) == {"state", "model", "revision", "reason", "blob"}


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


def test_module_scope_imports_no_torch():
    tree = ast.parse(Path(omnivoice_voice.__file__).read_text())
    roots = {name.split(".")[0] for name in _top_level_imports(tree)}
    assert not roots & {"torch", "torchaudio", "omnivoice", "huggingface_hub", "transformers"}
