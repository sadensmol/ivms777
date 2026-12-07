"""TECH-85 AC2, AC10: `POST /video/clip` on the models service (design §5.1, §11.2) over
`FakeBackend`, and `ModelsClient.video_clip` round-tripped against it. No model loads."""

import base64
import io

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.fake import FakeBackend

PROMPT = "the boat rocks gently as the morning light moves across the water"
SECONDS = 2.0
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _jpeg(size: tuple[int, int] = (160, 120)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _body(image: bytes, *, seconds: float = SECONDS, prompt: str = PROMPT) -> dict:
    return {"image": base64.b64encode(image).decode(), "prompt": prompt, "seconds": seconds}


def _models_client(profile: str) -> ModelsClient:
    transport = TestClient(create_models_app(FakeBackend(profile)))._transport
    return ModelsClient("http://modelsvc", transport=transport)


def test_a_clip_answers_an_mp4_and_its_last_frame():
    with TestClient(create_models_app(FakeBackend("mac"))) as service:
        response = service.post("/video/clip", json=_body(_jpeg()))

    assert response.status_code == 200, response.text
    body = response.json()
    assert base64.b64decode(body["video"])[4:8] == b"ftyp"
    last_frame = base64.b64decode(body["last_frame"])
    assert last_frame[:8] == PNG_SIGNATURE
    assert body["seconds"] > 0
    assert body["fps"] > 0
    assert body["width"] > 0 and body["height"] > 0
    assert body["model"]


@pytest.mark.parametrize(("image", "seconds"), [
    pytest.param(b"this is not an image", SECONDS, id="not-an-image"),
    pytest.param(None, 0.0, id="zero-seconds"),
    pytest.param(None, -1.0, id="negative-seconds"),
])
def test_a_clip_of_bad_input_is_a_422(image, seconds):
    with TestClient(create_models_app(FakeBackend("mac"))) as service:
        response = service.post("/video/clip", json=_body(image or _jpeg(), seconds=seconds))

    assert response.status_code == 422, response.text


def test_a_clip_on_a_profile_without_a_video_model_is_a_503():
    with TestClient(create_models_app(FakeBackend("jetson"))) as service:
        response = service.post("/video/clip", json=_body(_jpeg()))

    assert response.status_code == 503, response.text
    assert response.json()["detail"]


def test_the_client_round_trips_a_clip():
    clip = _models_client("mac").video_clip(_jpeg(), PROMPT, SECONDS)

    assert clip.video[4:8] == b"ftyp"
    assert clip.last_frame[:8] == PNG_SIGNATURE
    assert clip.seconds > 0
    assert clip.width > 0 and clip.height > 0
    assert clip.model


def test_the_client_raises_when_the_profile_has_no_video_model():
    with pytest.raises(httpx.HTTPStatusError) as refused:
        _models_client("jetson").video_clip(_jpeg(), PROMPT, SECONDS)

    assert refused.value.response.status_code == 503
