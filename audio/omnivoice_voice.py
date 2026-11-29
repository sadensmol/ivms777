"""OmniVoice voice copy in a `TorchWorker` child, on the Jetson (design §5.1, §8.1, §11.1).

Models-service-only, like every other module in `audio/`. It speaks a SAVED voice: each
voice token in a request carries one example WAV and the words Whisper heard in it.
OmniVoice clones from the clip AND its words; a take without words is refused, because
the package would otherwise load its own Whisper to hear them (`omnivoice.py:809-813`),
a second copy of a model the service already hosts (CLAUDE.md § "One model process").

Module scope imports no torch, no omnivoice and no huggingface_hub, exactly like
`audio/voxcpm_voice.py`: the pure helpers (`check_references`, `check_reference`,
`missing_files`, `payload_mismatch`) are unit-tested, and importing them must not build a
torch context in the importing process.

Building the conditioning encodes the clip with the audio tokenizer, so the child
returns it as an opaque blob: a `torch.save` of a dict of plain values and one tensor,
read back with `weights_only=True`. A film or test that sends a stored blob back has the
child restore it when its model key, revision, omnivoice version, clip sha256 and words
match.

Licence: Apache-2.0 for the code; the weights are CC-BY-NC 4.0, non-commercial.
"""

import re
from io import BytesIO
from pathlib import Path

import numpy as np

from audio.segments import speak_passages
from audio.silero_voice import split_text
from storage.wav import decode_wav, encode_wav

MODEL_KEY = "omnivoice"
PAYLOAD_FORMAT = 1
# Every file the pinned snapshot must hold. Without `audio_tokenizer/` the package fetches
# `eustlb/higgs-audio-v2-tokenizer` at no revision (`omnivoice.py:352-357`).
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
    "audio_tokenizer/preprocessor_config.json",
)


def check_references(voice: str | None, voices: list[str | None] | None,
                     references: dict | None) -> list[str]:
    """The voice tokens this request speaks, in first-use order.

    `voice` and every non-empty `voices[i]` must be keys of `references`: this child has
    no preset speakers, so a name without an example clip cannot be spoken.
    """
    if not references:
        raise ValueError("OmniVoice speaks saved voices only: the request has no references")
    used: list[str] = []
    for token in [voice, *(name for name in (voices or []) if name)]:
        if token not in references:
            raise ValueError(f"voice {token!r} has no reference clip")
        if token not in used:
            used.append(token)
    return used


def check_reference(token: str, ref: dict) -> str:
    """The take's heard words. Raises with a readable reason for what this child refuses."""
    if ref.get("adapter") is not None:
        raise ValueError(f"voice {token!r}: this voice child was built without LoRA")
    if ref.get("use_clip", True) is False:
        raise ValueError(f"voice {token!r}: this voice child speaks only from the take's clip")
    if "controls" in ref:
        raise ValueError(f"voice {token!r}: this voice child takes no generation settings")
    transcript = ref.get("transcript")
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError(f"voice {token!r}: the take has no heard words yet, and OmniVoice "
                         "clones from the clip and its words")
    return transcript


def missing_files(path: Path) -> list[str]:
    """The `REQUIRED_FILES` the snapshot folder does not hold."""
    return [name for name in REQUIRED_FILES if not (path / name).is_file()]


def payload_mismatch(payload, revision: str, version: str, sha256: str,
                     transcript: str) -> str | None:
    """Why a restored payload cannot be used, or `None` when every field matches."""
    if not isinstance(payload, dict) or payload.get("ref_audio_tokens") is None:
        return "stored conditioning is invalid"
    if (payload.get("format") != PAYLOAD_FORMAT or payload.get("model") != MODEL_KEY
            or not isinstance(payload.get("ref_text"), str)
            or not isinstance(payload.get("ref_rms"), int | float)):
        return "stored conditioning is invalid"
    if payload.get("revision") != revision:
        return "stored for another revision"
    if payload.get("omnivoice") != version:
        return "omnivoice version changed"
    if payload.get("sha256") != sha256:
        return "clip changed"
    if payload.get("transcript") != transcript:
        return "transcript changed"
    return None


def pick_blob(ref: dict, revision: str) -> tuple[bytes | None, str | None]:
    """`(blob, None)` for the newest stored conditioning of this model at `revision`, else
    `(None, reason)`."""
    stored = [c for c in (ref.get("conditioning") or []) if c.get("model") == MODEL_KEY]
    if not stored:
        return None, "no stored conditioning"
    matching = [c for c in stored if c.get("revision") == revision]
    if not matching:
        return None, "stored for another revision"
    return matching[-1]["blob"], None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _omnivoice_version() -> str:
    from importlib.metadata import version

    return version("omnivoice")


def _torch_save(payload: dict) -> bytes:
    import torch

    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _torch_load(blob: bytes):
    import torch

    return torch.load(BytesIO(blob), map_location="cpu", weights_only=True)


def _is_token_tensor(value) -> bool:
    """A prompt's audio tokens are a `(C, T)` integer tensor (`omnivoice.py:124-127`); a
    blob of plain values passes `weights_only=True` and would fail only at synthesis."""
    import torch

    return isinstance(value, torch.Tensor) and value.dim() == 2 and not value.is_floating_point()


def _waveform(samples: np.ndarray):
    import torch

    return torch.from_numpy(samples).unsqueeze(0)


class OmniVoiceVoice:
    def __init__(self, repo: str, device: str, revision: str) -> None:
        # GPU only (`docs/design.md` §5), and CUDA only: under MPS the package runs its
        # audio tokenizer on the CPU (`omnivoice.py:359-363`).
        if not str(device).startswith("cuda"):
            raise RuntimeError(f"OmniVoice runs on cuda only, not {device!r}")

        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            path = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError as exc:
            raise RuntimeError(
                f"OmniVoice weights for {revision} are not on disk: run `make run-jetson`, "
                "which downloads them"
            ) from exc
        # The snapshot folder is the commit; anything else is another revision.
        if path.name != revision:
            raise RuntimeError(
                f"OmniVoice snapshot {path.name!r} is not the pinned revision {revision!r}"
            )
        missing = missing_files(path)
        if missing:
            raise RuntimeError(f"OmniVoice snapshot {revision} misses {', '.join(missing)}")

        import torch
        from omnivoice.models.omnivoice import OmniVoice, VoiceClonePrompt

        model = OmniVoice.from_pretrained(str(path), device_map=device, dtype=torch.float16)
        self.repo = repo
        self.device = device
        self._setup(model, revision, save=_torch_save, load=_torch_load,
                    prompt=VoiceClonePrompt, waveform=_waveform, tokens_ok=_is_token_tensor,
                    version=_omnivoice_version())

    @classmethod
    def loaded(cls, model, revision: str, *, save, load, prompt, tokens_ok,
               waveform=np.asarray, version: str = "test") -> "OmniVoiceVoice":
        """A child around an already built model — the test seam.

        `save` and `load` replace `torch.save` / `torch.load`, `prompt` the package's
        `VoiceClonePrompt`, `tokens_ok` the tensor check and `waveform` the numpy → tensor
        step, so a test drives every
        path with pickle and a fake model, and never imports torch.
        """
        voice = cls.__new__(cls)
        voice.repo = None
        voice.device = None
        voice._setup(model, revision, save=save, load=load, prompt=prompt,
                     waveform=waveform, tokens_ok=tokens_ok, version=version)
        return voice

    def _setup(self, model, revision: str, *, save, load, prompt, waveform, tokens_ok,
               version: str) -> None:
        self._model = model
        self.revision = revision
        self.sample_rate = int(model.sampling_rate)
        self._save = save
        self._load = load
        self._prompt = prompt
        self._waveform = waveform
        self._tokens_ok = tokens_ok
        self._version = version

    def warm(self) -> None:
        """Resident must MEAN resident (§8.1): one short call with no reference at load."""
        self._model.generate(text="Ready.", language="en")

    def speak(self, text: str, voice: str | None = None,
              segments: list[str] | None = None,
              voices: list[str | None] | None = None,
              references: dict | None = None, language: str | None = None) -> dict:
        """One WAV for the whole script, every passage in its saved voice, in `language`.

        Same-voice passages are one run (`audio/segments.py`). A run is cut again into
        sentence pieces of at most 500 characters, as the VoxCPM2 child does; the pieces
        join with no gap.
        """
        used = check_references(voice, voices, references)
        transcripts = {token: check_reference(token, references[token]) for token in used}  # pragma: allowlist secret
        prompts: dict[str, object] = {}
        conditioning: dict[str, dict] = {}
        for token in used:
            prompt, state, blob, reason = self._conditioning(references[token],
                                                             transcripts[token])
            prompts[token] = prompt
            conditioning[token] = {
                "state": state, "model": MODEL_KEY, "revision": self.revision,
                "reason": reason, "blob": blob,
            }

        def speak_one(passage: str, token: str):
            spoken = [
                np.asarray(self._model.generate(text=piece, language=language,
                                                voice_clone_prompt=prompts[token])[0],
                           dtype=np.float32).reshape(-1)
                for piece in split_text(_normalise(passage))
            ]
            return np.concatenate(spoken) if spoken else np.zeros(1, dtype=np.float32)

        chunks = [c for c in (segments or []) if c and c.strip()] or [text]
        samples, timings = speak_passages(
            chunks, list(voices or []), voice, speak_one, self.sample_rate
        )
        return {
            "audio": encode_wav(samples, self.sample_rate),
            "sample_rate": self.sample_rate,
            "model": MODEL_KEY,
            "revision": self.revision,
            "segments": timings,
            "conditioning": conditioning,
            "adapters": {token: {"state": "none", "sha256": None} for token in used},
        }

    def _conditioning(self, ref: dict, transcript: str) -> tuple[object, str, bytes | None,
                                                                 str | None]:
        """`(prompt, state, blob, reason)` for one voice token.

        `restored` rebuilds the prompt from the stored blob (no blob goes back). `built`
        encodes the clip and returns the new blob with the reason the stored one was not
        used.
        """
        blob, reason = pick_blob(ref, self.revision)
        if blob is not None:
            try:
                payload = self._load(blob)
            except Exception:  # noqa: BLE001 - an unreadable blob is rebuilt, not fatal
                payload = None
            reason = payload_mismatch(payload, self.revision, self._version, ref["sha256"],
                                      transcript)
            if reason is None and not self._tokens_ok(payload["ref_audio_tokens"]):
                reason = "stored conditioning is invalid"
            if reason is None:
                prompt = self._prompt(ref_audio_tokens=payload["ref_audio_tokens"],
                                      ref_text=payload["ref_text"], ref_rms=payload["ref_rms"])
                return prompt, "restored", None, None

        samples, rate = decode_wav(ref["audio"])
        prompt = self._model.create_voice_clone_prompt(
            ref_audio=(self._waveform(samples), rate), ref_text=transcript)
        payload = {
            "format": PAYLOAD_FORMAT, "model": MODEL_KEY, "revision": self.revision,
            "omnivoice": self._version, "sha256": ref["sha256"], "transcript": transcript,
            "ref_audio_tokens": prompt.ref_audio_tokens.detach().cpu(),
            "ref_text": prompt.ref_text, "ref_rms": float(prompt.ref_rms),
        }
        return prompt, "built", self._save(payload), reason
