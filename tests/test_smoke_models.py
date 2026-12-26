"""The board smoke step of `make run-jetson` (`scripts/smoke_models.py`, design §3.1).

It calls image embedding, caption, face detection, speech and speech recognition once
each. The models service here is the real HTTP surface (`create_models_app`) over the
jetson `FakeBackend`, so every request the step sends meets the endpoint's own checks.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend
from modelsvc.downloads import WeightsNotReady
from modelsvc.voice_bakes import BakeRunning
from scripts.smoke_models import main

URL = "http://localhost:9000"
ENDPOINTS = ("/embed/image", "/caption", "/faces/detect", "/speak", "/voice/transcribe")
METHODS = ("embed_image", "caption", "detect_faces", "speak", "transcribe")


class _Board(FakeBackend):
    """The jetson fake backend; `failures` maps a backend method to the error it raises."""

    def __init__(self, failures: dict[str, Exception] | None = None) -> None:
        super().__init__("jetson")
        self.failures = failures or {}
        self.reached: list[str] = []

    def _answer(self, method: str, answer, *args, **kwargs):
        self.reached.append(method)
        if method in self.failures:
            raise self.failures[method]
        return answer(*args, **kwargs)

    def embed_image(self, images):
        return self._answer("embed_image", super().embed_image, images)

    def caption(self, image):
        return self._answer("caption", super().caption, image)

    def detect_faces(self, image):
        return self._answer("detect_faces", super().detect_faces, image)

    def speak(self, *args, **kwargs):
        return self._answer("speak", super().speak, *args, **kwargs)

    def transcribe(self, audio, language):
        return self._answer("transcribe", super().transcribe, audio, language)


def _smoke(board: _Board) -> int:
    with TestClient(create_models_app(board), base_url=URL) as client:
        return main(["--url", URL], client=client)


def test_five_answers_of_200_pass_the_step():
    board = _Board()

    code = _smoke(board)

    assert code == 0
    assert sorted(board.reached) == sorted(METHODS)


@pytest.mark.parametrize(("method", "error", "path", "status"), [
    pytest.param("embed_image", WeightsNotReady("SigLIP is downloading (1.0 of 4.3 GB)"),
                 "/embed/image", 503, id="embed"),
    pytest.param("caption", WeightsNotReady("gemma4-E2B could not download: timed out"),
                 "/caption", 503, id="caption"),
    pytest.param("detect_faces",
                 RuntimeError("faces failed to load: RuntimeError: face weights are not on "
                              "disk: revision d097159, run `make models`"),
                 "/faces/detect", 503, id="faces"),
    pytest.param("speak",
                 RuntimeError("KokoroVoice failed to load: torch.jit has no attribute script"),
                 "/speak", 500, id="speak"),
    pytest.param("transcribe", BakeRunning("a voice is being baked (40%); try again when it ends"),
                 "/voice/transcribe", 409, id="transcribe"),
])
def test_a_failed_endpoint_fails_the_step_with_its_status_and_message_and_the_rest_still_run(
    method: str, error: Exception, path: str, status: int, capsys: pytest.CaptureFixture[str]
):
    board = _Board({method: error})

    code = _smoke(board)

    out, err = capsys.readouterr()
    assert code == 1
    assert any(f"POST {path} {status}" in line and str(error) in line
               for line in (out + err).splitlines())
    assert sorted(board.reached) == sorted(METHODS)


def test_an_unreachable_service_fails_every_call_with_its_reason(
    capsys: pytest.CaptureFixture[str],
):
    reached: list[str] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        reached.append(request.url.path)
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(refuse), base_url=URL) as client:
        code = main(["--url", URL], client=client)

    out, err = capsys.readouterr()
    lines = (out + err).splitlines()
    assert code == 1
    assert sorted(reached) == sorted(ENDPOINTS)
    for path in ENDPOINTS:
        assert any(f"POST {path}" in line and "connection refused" in line for line in lines), path
