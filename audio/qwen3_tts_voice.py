"""Qwen3-TTS 12Hz 0.6B Base voice copy in a `TorchWorker` child, on the Jetson (design §5.1,
§8.1, §11.1). TRIAL ONLY: the board trial keeps it or removes it with its tests.

Models-service-only, like every other module in `audio/`. It speaks a SAVED voice: each
voice token in a request carries one example WAV and the words Whisper heard in it.
Qwen3-TTS clones in its ICL mode from the clip AND its words; a take without words is
refused with the same reasons as the OmniVoice child.

Module scope imports no torch, no qwen_tts and no huggingface_hub, exactly like
`audio/omnivoice_voice.py`: the pure helpers (`check_references`, `check_reference`,
`package_language`, `payload_mismatch`) are unit-tested, and importing them must not build a torch context in the importing process.

Building the conditioning encodes the clip with the speech tokenizer and the speaker
encoder, so the child returns it as an opaque blob: a `torch.save` of a dict of plain values
and two tensors, read back with `weights_only=True`. A film or test that sends a stored blob
back has the child restore it when its model key, revision, qwen-tts version, clip sha256
and words match.

Licence: Apache-2.0, code and weights.
"""

import re
from io import BytesIO
from pathlib import Path

import numpy as np

from audio.segments import speak_passages
from audio.silero_voice import split_text
from storage.wav import decode_wav, encode_wav

MODEL_KEY = "qwen3-tts-0.6b-base"
PAYLOAD_FORMAT = 1
# The package checks a language by its lower-cased English name
# (`qwen3_tts_model.py:151-163`, `modeling_qwen3_tts.py:2110-2116`).
LANGUAGES = {"en": "English", "ru": "Russian"}


def check_references(voice: str | None, voices: list[str | None] | None,
                     references: dict | None) -> list[str]:
    """The voice tokens this request speaks, in first-use order.

    `voice` and every non-empty `voices[i]` must be keys of `references`: this child has
    no preset speakers, so a name without an example clip cannot be spoken.
    """
    if not references:
        raise ValueError("Qwen3-TTS speaks saved voices only: the request has no references")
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
        raise ValueError(f"voice {token!r}: the take has no heard words yet, and Qwen3-TTS "
                         "clones from the clip and its words")
    return transcript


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


def package_language(language: str | None) -> str:
    """The package's name for the target `language` code; `Auto` when none is given."""
    if language is None:
        return "Auto"
    if language not in LANGUAGES:
        raise ValueError(f"Qwen3-TTS speaks {', '.join(LANGUAGES)} here, not {language!r}")
    return LANGUAGES[language]


def payload_mismatch(payload, revision: str, version: str, sha256: str,
                     transcript: str) -> str | None:
    """Why a restored payload cannot be used, or `None` when every field matches."""
    if (not isinstance(payload, dict) or payload.get("ref_code") is None
            or payload.get("ref_spk_embedding") is None):
        return "stored conditioning is invalid"
    if (payload.get("format") != PAYLOAD_FORMAT or payload.get("model") != MODEL_KEY
            or not isinstance(payload.get("ref_text"), str)):
        return "stored conditioning is invalid"
    if payload.get("revision") != revision:
        return "stored for another revision"
    if payload.get("qwen_tts") != version:
        return "qwen-tts version changed"
    if payload.get("sha256") != sha256:
        return "clip changed"
    if payload.get("transcript") != transcript:
        return "transcript changed"
    return None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _qwen_tts_version() -> str:
    from importlib.metadata import version

    return version("qwen-tts")


def _torch_save(payload: dict) -> bytes:
    import torch

    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _torch_load(blob: bytes):
    import torch

    return torch.load(BytesIO(blob), map_location="cpu", weights_only=True)


def _are_prompt_tensors(ref_code, ref_spk_embedding) -> bool:
    """The codes are a `(T, Q)` integer tensor and the speaker embedding a `(D,)` float one
    (`modeling_qwen3_tts.py:1986-1988`, `:1963`); a blob of plain values passes
    `weights_only=True` and would fail only at synthesis."""
    import torch

    return (isinstance(ref_code, torch.Tensor) and ref_code.dim() == 2
            and not ref_code.is_floating_point()
            and isinstance(ref_spk_embedding, torch.Tensor) and ref_spk_embedding.dim() == 1
            and ref_spk_embedding.is_floating_point())


class Qwen3TTSVoice:
    def __init__(self, repo: str, device: str, revision: str) -> None:
        # GPU only (`docs/design.md` §5), and CUDA only: the board is the only target.
        if not str(device).startswith("cuda"):
            raise RuntimeError(f"Qwen3-TTS runs on cuda only, not {device!r}")

        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            path = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError as exc:
            raise RuntimeError(
                f"Qwen3-TTS weights for {revision} are not on disk: run `make run-jetson`, "
                "which downloads them"
            ) from exc
        # The snapshot folder is the commit; anything else is another revision.
        if path.name != revision:
            raise RuntimeError(
                f"Qwen3-TTS snapshot {path.name!r} is not the pinned revision {revision!r}"
            )

        import torch
        from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

        model = Qwen3TTSModel.from_pretrained(str(path), device_map=device,
                                              dtype=torch.bfloat16)
        self.repo = repo
        self.device = device
        self._setup(model, revision, save=_torch_save, load=_torch_load,
                    prompt=VoiceClonePromptItem, tensors_ok=_are_prompt_tensors,
                    version=_qwen_tts_version())

    @classmethod
    def loaded(cls, model, revision: str, *, save, load, prompt, tensors_ok,
               version: str = "test") -> "Qwen3TTSVoice":
        """A child around an already built model — the test seam.

        `save` and `load` replace `torch.save` / `torch.load`, `prompt` the package's
        `VoiceClonePromptItem` and `tensors_ok` the tensor check, so a test drives every
        path with pickle and a fake model, and never imports torch.
        """
        voice = cls.__new__(cls)
        voice.repo = None
        voice.device = None
        voice._setup(model, revision, save=save, load=load, prompt=prompt,
                     tensors_ok=tensors_ok, version=version)
        return voice

    def _setup(self, model, revision: str, *, save, load, prompt, tensors_ok,
               version: str) -> None:
        self._model = model
        self.revision = revision
        # The rate `generate_voice_clone` returns is this one (`qwen3_tts_tokenizer.py:365`).
        self.sample_rate = int(model.model.speech_tokenizer.get_output_sample_rate())
        self._save = save
        self._load = load
        self._prompt = prompt
        self._tensors_ok = tensors_ok
        self._version = version

    def warm(self) -> None:
        """Resident must MEAN resident (§8.1): one short call at load.

        The Base model speaks only a cloned voice, so the call clones a one-second tone
        from its speaker embedding alone (`x_vector_only_mode`, which needs no words).
        """
        seconds = np.arange(self.sample_rate, dtype=np.float32) / self.sample_rate
        tone = (0.1 * np.sin(2 * np.pi * 220.0 * seconds)).astype(np.float32)
        self._model.generate_voice_clone(text="Ready.", language="English",
                                         ref_audio=(tone, self.sample_rate),
                                         x_vector_only_mode=True, max_new_tokens=64)

    def speak(self, text: str, voice: str | None = None,
              segments: list[str] | None = None,
              voices: list[str | None] | None = None,
              references: dict | None = None, language: str | None = None) -> dict:
        """One WAV for the whole script, every passage in its saved voice, in `language`.

        Same-voice passages are one run (`audio/segments.py`). A run is cut again into
        sentence pieces of at most 500 characters, as the VoxCPM2 child does; the pieces
        join with no gap.
        """
        target = package_language(language)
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
                np.asarray(self._model.generate_voice_clone(
                    text=piece, language=target, voice_clone_prompt=[prompts[token]])[0][0],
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

        `restored` rebuilds the prompt item from the stored blob (no blob goes back).
        `built` encodes the clip and returns the new blob with the reason the stored one was
        not used.
        """
        blob, reason = pick_blob(ref, self.revision)
        if blob is not None:
            try:
                payload = self._load(blob)
            except Exception:  # noqa: BLE001 - an unreadable blob is rebuilt, not fatal
                payload = None
            reason = payload_mismatch(payload, self.revision, self._version, ref["sha256"],
                                      transcript)
            if reason is None and not self._tensors_ok(payload["ref_code"],
                                                       payload["ref_spk_embedding"]):
                reason = "stored conditioning is invalid"
            if reason is None:
                # CPU tensors are fine: the package moves them to the model's device
                # (`modeling_qwen3_tts.py:1963`, `:2192`).
                prompt = self._prompt(ref_code=payload["ref_code"],
                                      ref_spk_embedding=payload["ref_spk_embedding"],
                                      x_vector_only_mode=False, icl_mode=True,
                                      ref_text=payload["ref_text"])
                return prompt, "restored", None, None

        [prompt] = self._model.create_voice_clone_prompt(ref_audio=decode_wav(ref["audio"]),
                                                         ref_text=transcript)
        payload = {
            "format": PAYLOAD_FORMAT, "model": MODEL_KEY, "revision": self.revision,
            "qwen_tts": self._version, "sha256": ref["sha256"], "transcript": transcript,
            "ref_code": prompt.ref_code.detach().cpu(),
            "ref_spk_embedding": prompt.ref_spk_embedding.detach().cpu(),
            "ref_text": prompt.ref_text,
        }
        return prompt, "built", self._save(payload), reason
