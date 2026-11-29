"""Voice sub-backend (design §5.1, §11.1).

Torch-free by construction, exactly like `SiglipBackend`: Kokoro lives in a
`TorchWorker` child, so this module imports nothing from `audio/` and the models
PARENT process never builds a CUDA context for it.

`provider`, not a snapshot: switching the `voice` slot builds a NEW child (§4.1), so
the live worker is asked for on every call.
"""


class VoiceBackend:
    def __init__(self, provider) -> None:
        self._provider = provider

    def speak(self, text: str, voice: str | None = None,
              segments: list[str] | None = None,
              voices: list[str | None] | None = None,
              references: dict | None = None, language: str | None = None) -> dict:
        # The fifth and sixth arguments go only to the voice-copy child: Kokoro and Silero
        # take four, and a request without references must reach them exactly as before.
        # The language is the TEXT's: a reference carries its take's own language, which
        # differs in a cross-language film (§5.1).
        if references is None:
            return self._provider().call("speak", text, voice, segments, voices)
        return self._provider().call("speak", text, voice, segments, voices, references,
                                     language)
