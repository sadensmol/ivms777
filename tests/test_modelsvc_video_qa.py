"""TECH-186 and TECH-276: the models service's film job routes and its anemica caller token
(design §5.1, §11.2), the anemica client behind them, and `ModelsClient` round-trip against
them. anemica is a fake at its HTTP contract (`httpx.MockTransport`); the token file lives
in `tmp_path`.
"""

import base64
import io
import logging
import stat
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from animation.anemica import AnemicaClient, AnemicaFailed, FilmShot, JobId
from config import Settings
from inference.models_client import FilmShot as ClientShot
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.composite import CompositeBackend
from modelsvc.backends.fake import FakeBackend
from modelsvc.video_token import VideoTokenFile

JOB = "4f1d2c8e-6a3b-4c51-9d0e-2b7f8a9c1e55"
OTHER_JOB = "9b2e7d41-0c3a-4f6e-8a1d-5e4f3c2b1a09"
ANEMICA_HOST = "anemica.sadensmol.com"
ANEMICA_URL = f"https://{ANEMICA_HOST}"
TOKEN = "anm-qa-caller-5f0c9a7e3b1d2468ace0bdf13579bdf02468ace1"
NEW_TOKEN = "anm-qa-caller-new-9b2e7d410c3a4f6e8a1d5e4f3c2b1a09"
SECRETS = (TOKEN, NEW_TOKEN)
CLIP_NAME = "shot-01.mp4"
CLIP_KEY = f"jobs/{JOB}/{CLIP_NAME}"
CLIP_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"qa clip of shot one" * 16
PROMPT = "the boat rocks gently as the morning light moves across the water"
VIDEO_MODEL = "anemica-wan2.2-i2v"
NO_TOKEN_REASON = "no anemica token is set on this device"
NIL_JOB = "00000000-0000-0000-0000-000000000000"
MIB = 1024 * 1024
OLD_ENVIRONMENT = {
    "IVMS777_ANEMICA_URL": "https://old-anemica.example.invalid",
    "IVMS777_ANEMICA_API_KEY": "qa-old-environment-api-key-0123456789",
    "IVMS777_ANEMICA_R2_ENDPOINT": "https://old-account.r2.cloudflarestorage.example.invalid",
    "IVMS777_ANEMICA_R2_BUCKET": "anemica-films",
    "IVMS777_ANEMICA_R2_ACCESS_KEY_ID": "QAOLDREADONLYKEYID0123",
    "IVMS777_ANEMICA_R2_SECRET_ACCESS_KEY": "qa-old-r2-secret-access-key-0123456789",
}


def _jpeg(size: tuple[int, int] = (160, 120)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (40, 200, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _gif() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (40, 40, 200)).save(buffer, format="GIF")
    return buffer.getvalue()


def _jpeg_of(size_bytes: int) -> bytes:
    picture = _jpeg()
    return picture + b"\x00" * (size_bytes - len(picture))


def _shot(image: bytes | None = None, *, prompt: str = PROMPT, seconds: int = 6,
          encoded: str | None = None) -> dict:
    return {"image": encoded if encoded is not None else base64.b64encode(
        image if image is not None else _jpeg()).decode(), "prompt": prompt, "seconds": seconds}


def _job(status: str = "running", stage: str = "making_clips", percent: int = 50,
         clips: tuple[tuple[int, str], ...] = ((1, CLIP_KEY),), error: dict | None = None) -> dict:
    body = {"id": JOB, "status": status, "stage": stage, "percent": percent,
            "clips": [{"shot": shot, "clip": key, "last_frame": key.replace(".mp4", "-last.png")}
                      for shot, key in clips]}
    if error is not None:
        body["error"] = error
    return body


class FakeAnemica:
    """anemica's caller API: `POST /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/files/{name}`
    and `POST /jobs/{id}/cancel`. A Bearer key it does not accept answers 401 (with the
    key in its message), and an unknown job or file answers 404."""

    def __init__(self, *, job: dict | None = None, files: dict[str, bytes] | None = None,
                 accepted: tuple[str, ...] = SECRETS, refuse: httpx.Response | None = None,
                 unreachable: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.unreachable = unreachable
        self._job = job if job is not None else _job()
        self._files = files if files is not None else {CLIP_NAME: CLIP_BYTES}
        self._accepted = accepted
        self._refuse = refuse

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.unreachable:
            raise httpx.ConnectError(f"[Errno 111] Connection refused: {ANEMICA_URL}",
                                     request=request)
        if self._refuse is not None:
            return self._refuse
        bearer = request.headers.get("authorization", "")
        if bearer.removeprefix("Bearer ") not in self._accepted:
            return httpx.Response(401, json={"error": {
                "code": "unauthorized", "message": f"unknown API key {bearer}"}})
        route = (request.method, request.url.path)
        if route == ("POST", "/jobs"):
            return httpx.Response(200, json=_job("queued", "queued", 0, clips=()))
        if route == ("GET", f"/jobs/{JOB}"):
            return httpx.Response(200, json=self._job)
        if route == ("POST", f"/jobs/{JOB}/cancel"):
            return httpx.Response(200, json={**self._job, "status": "cancelled"})
        name = request.url.path.removeprefix(f"/jobs/{JOB}/files/")
        if request.method == "GET" and name in self._files:
            return httpx.Response(200, content=self._files[name],
                                  headers={"content-type": "video/mp4"})
        return httpx.Response(404, json={"error": {"code": "not_found",
                                                   "message": "no such job or file"}})

    def posted(self) -> list[httpx.Request]:
        return [request for request in self.requests
                if (request.method, request.url.path) == ("POST", "/jobs")]

    def file_reads(self) -> list[httpx.Request]:
        return [request for request in self.requests if "/files/" in request.url.path]


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    return tmp_path / "secrets" / "anemica-token"


def _keep(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{token}\n", encoding="utf-8")
    path.chmod(0o600)


def _client(anemica: FakeAnemica, token: str = TOKEN) -> AnemicaClient:
    return AnemicaClient(token, transport=httpx.MockTransport(anemica))


def _backend(anemica: FakeAnemica, path: Path) -> CompositeBackend:
    return CompositeBackend(embed=None, video_token=VideoTokenFile(path),
                            anemica_transport=httpx.MockTransport(anemica))


def _service(anemica: FakeAnemica, path: Path, token: str | None = TOKEN) -> TestClient:
    if token is not None:
        _keep(path, token)
    return TestClient(create_models_app(_backend(anemica, path)))


def _outcome(call: Callable[[], object]) -> object:
    try:
        return call()
    except Exception as error:  # noqa: BLE001 - the test asserts on what was raised
        return error


def _holds_no_secret(text: str) -> bool:
    return not any(secret in text for secret in SECRETS)


def _sent_to_anemica_only(anemica: FakeAnemica, token: str) -> bool:
    return bool(anemica.requests) and all(
        (request.url.scheme, request.url.host) == ("https", ANEMICA_HOST)
        and request.headers.get("authorization") == f"Bearer {token}"
        for request in anemica.requests)


# --- TECH-186 AC1, TECH-276 AC10: one film job, followed, collected through the job API --


def test_the_models_client_starts_follows_collects_and_cancels_a_film_job(token_file):
    anemica = FakeAnemica()
    picture = _jpeg()
    with _service(anemica, token_file) as service:
        models = ModelsClient("http://modelsvc", transport=service._transport)

        job = _outcome(lambda: models.start_film(
            [ClientShot(image=picture, prompt=PROMPT, seconds=6)]))
        status = _outcome(lambda: models.film_status(JOB))
        clip = _outcome(lambda: models.film_clip(JOB, 0))
        cancelled = _outcome(lambda: models.cancel_film(JOB))

    assert job == JOB, job
    (posted,) = anemica.posted()
    (sent,) = httpx.Response(200, content=posted.content).json()["shots"]
    assert base64.b64decode(sent["photo"]) == picture
    assert (sent["prompt"], sent["seconds"]) == (PROMPT, 6)
    assert (status.status, status.stage, status.percent) == ("running", "making_clips", 50)
    assert status.error is None
    assert tuple(status.shots_ready) == (0,)
    assert clip == CLIP_BYTES, clip
    assert [request.url.path for request in anemica.file_reads()] == [
        f"/jobs/{JOB}/files/{CLIP_NAME}"]
    assert cancelled is None, cancelled
    assert ("POST", f"/jobs/{JOB}/cancel") in [
        (request.method, request.url.path) for request in anemica.requests]
    assert _sent_to_anemica_only(anemica, TOKEN)


def test_a_clip_anemica_has_not_saved_is_a_404_and_reads_nothing(token_file):
    anemica = FakeAnemica()
    with _service(anemica, token_file) as service:
        response = service.get(f"/video/films/{JOB}/clips/1")

    assert response.status_code == 404, response.text
    assert response.json()["detail"]
    assert anemica.file_reads() == []


def test_a_clip_file_the_job_api_does_not_have_is_a_404_with_a_reason(token_file):
    anemica = FakeAnemica(files={})
    with _service(anemica, token_file) as service:
        response = service.get(f"/video/films/{JOB}/clips/0")

    assert response.status_code == 404, response.text
    assert response.json()["detail"]
    assert _holds_no_secret(response.text), response.text
    assert [request.url.path for request in anemica.file_reads()] == [
        f"/jobs/{JOB}/files/{CLIP_NAME}"]


@pytest.mark.parametrize("key", [
    pytest.param(f"jobs/{OTHER_JOB}/shot-01.mp4", id="another-job"),
    pytest.param(f"jobs/{JOB}/../../private/shot-01.mp4", id="path-traversal"),
    pytest.param(f"jobs/{JOB}/shot-01.mp4?x-id=DeleteObject", id="query"),
    pytest.param(f"jobs/{JOB}/notes.txt", id="not-a-clip"),
])
def test_a_clip_key_outside_the_job_is_refused_and_never_read(token_file, key):
    anemica = FakeAnemica(job=_job(clips=((1, key),)))
    with _service(anemica, token_file) as service:
        response = service.get(f"/video/films/{JOB}/clips/0")

    assert response.status_code == 502, response.text
    assert anemica.file_reads() == []


@pytest.mark.parametrize("name", [
    pytest.param("cost.json", id="cost"),
    pytest.param("caller.json", id="caller"),
    pytest.param("input/shot-01.jpg", id="input"),
    pytest.param("../shot-01.mp4", id="path-traversal"),
    pytest.param("shot-1.mp4", id="one-digit"),
])
def test_the_client_never_asks_for_a_job_file_that_is_not_a_clip_or_a_last_frame(name):
    anemica = FakeAnemica(files={name: CLIP_BYTES})

    raised = _outcome(lambda: _client(anemica).file(JobId(JOB), name))

    assert isinstance(raised, AnemicaFailed), raised
    assert str(raised)
    assert anemica.requests == []


@pytest.mark.parametrize("call", [
    pytest.param(lambda client: client.status(JobId("../jobs")), id="status"),
    pytest.param(lambda client: client.cancel(JobId(f"{JOB}/../../admin")), id="cancel"),
])
def test_a_job_id_that_is_not_a_uuid_never_reaches_anemica(call):
    anemica = FakeAnemica()

    raised = _outcome(lambda: call(_client(anemica)))

    assert isinstance(raised, AnemicaFailed), raised
    assert anemica.requests == []


# --- TECH-276 AC9: every call goes to the fixed address with the caller token -----------


def test_the_anemica_client_sends_the_film_with_the_bearer_key():
    anemica = FakeAnemica()
    picture = _png()

    job = _outcome(lambda: _client(anemica).start(
        [FilmShot(photo=picture, prompt=PROMPT, seconds=12)]))

    assert job == JOB, job
    (posted,) = anemica.posted()
    assert str(posted.url) == f"{ANEMICA_URL}/jobs"
    assert posted.headers["authorization"] == f"Bearer {TOKEN}"
    (sent,) = httpx.Response(200, content=posted.content).json()["shots"]
    assert (base64.b64decode(sent["photo"]), sent["prompt"], sent["seconds"]) == (
        picture, PROMPT, 12)


def test_old_anemica_and_r2_settings_change_neither_the_address_nor_the_token(
        tmp_path, monkeypatch):
    for name, value in OLD_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    settings = Settings(data_dir=tmp_path)
    _keep(settings.video_token_path, TOKEN)
    anemica = FakeAnemica()
    with TestClient(create_models_app(CompositeBackend(
            embed=None, video_token=VideoTokenFile(settings.video_token_path),
            anemica_transport=httpx.MockTransport(anemica)))) as service:
        started = service.post("/video/films", json={"shots": [_shot()]})
        clip = service.get(f"/video/films/{JOB}/clips/0")

    assert started.status_code == 200, started.text
    assert clip.status_code == 200, clip.text
    assert _sent_to_anemica_only(anemica, TOKEN)
    sent = " ".join(f"{request.url} {dict(request.headers)}" for request in anemica.requests)
    assert not any(value in sent for value in OLD_ENVIRONMENT.values()
                   if value != "anemica-films"), sent


def test_a_call_anemica_refuses_gives_its_reason_and_tries_no_other_address():
    anemica = FakeAnemica(accepted=(NEW_TOKEN,))

    raised = _outcome(lambda: _client(anemica, TOKEN).start(
        [FilmShot(photo=_jpeg(), prompt=PROMPT, seconds=6)]))

    assert isinstance(raised, AnemicaFailed), raised
    assert "401" in str(raised), raised
    assert len(anemica.requests) == 1
    assert _sent_to_anemica_only(anemica, TOKEN)


# --- TECH-276 AC6: the token goes only to anemica, never into a reason or a log line -----


def _start(client: AnemicaClient) -> object:
    return client.start([FilmShot(photo=_jpeg(), prompt=PROMPT, seconds=6)])


@pytest.mark.parametrize(("call", "named"), [
    pytest.param(lambda: _start(_client(FakeAnemica(accepted=()))), ("401",),
                 id="anemica-401"),
    pytest.param(lambda: _client(FakeAnemica(refuse=httpx.Response(500, json={
        "error": {"code": "internal_error", "message": "QA-INTERNAL"}}))).status(JobId(JOB)),
        ("internal_error", "QA-INTERNAL"), id="anemica-500"),
    pytest.param(lambda: _start(_client(FakeAnemica(unreachable=True))), (),
                 id="anemica-unreachable"),
    pytest.param(lambda: _client(FakeAnemica(files={})).file(JobId(JOB), CLIP_NAME), (),
                 id="file-404"),
    pytest.param(lambda: _client(FakeAnemica(accepted=())).check(), ("401",), id="check-401"),
])
def test_no_failure_reason_or_log_line_holds_a_secret(caplog, call, named):
    caplog.set_level(logging.DEBUG)

    raised = _outcome(call)

    assert isinstance(raised, AnemicaFailed), raised
    reason = str(raised)
    assert reason
    for fragment in named:
        assert fragment.lower() in reason.lower(), reason
    assert _holds_no_secret(reason), reason
    assert _holds_no_secret(caplog.text), caplog.text


def test_a_film_job_anemica_fails_is_a_502_whose_reason_holds_no_secret(caplog, token_file):
    caplog.set_level(logging.DEBUG)
    anemica = FakeAnemica(refuse=httpx.Response(500, json={
        "error": {"code": "internal_error", "message": f"QA-INTERNAL Bearer {TOKEN}"}}))
    with _service(anemica, token_file) as service:
        response = service.post("/video/films", json={"shots": [_shot()]})

    assert response.status_code == 502, response.text
    assert response.json()["detail"]
    assert _holds_no_secret(caplog.text), caplog.text


def test_the_token_is_in_no_answer_or_log_line_of_the_models_service(caplog, token_file):
    caplog.set_level(logging.DEBUG)
    anemica = FakeAnemica(accepted=(TOKEN,), files={})
    with _service(anemica, token_file, token=None) as service:
        answers = [
            service.put("/video/token", json={"token": TOKEN}),
            service.put("/video/token", json={"token": NEW_TOKEN}),
            service.get("/video/spec"),
            service.post("/video/films", json={"shots": [_shot()]}),
            service.get(f"/video/films/{JOB}"),
            service.get(f"/video/films/{JOB}/clips/0"),
        ]

    assert [answer.status_code for answer in answers] == [200, 502, 200, 200, 200, 404], [
        answer.text for answer in answers]
    assert answers[0].json()["offered"] is True
    for answer in answers:
        assert _holds_no_secret(answer.text), answer.text
    assert _holds_no_secret(caplog.text), caplog.text


@pytest.mark.parametrize("token", [
    pytest.param(f"{TOKEN} {TOKEN}", id="space"),
    pytest.param(f"{TOKEN}\u00e9", id="not-ascii"),
])
def test_a_malformed_token_is_refused_without_echoing_it(caplog, token_file, token):
    caplog.set_level(logging.DEBUG)
    anemica = FakeAnemica()
    with _service(anemica, token_file, token=None) as service:
        response = service.put("/video/token", json={"token": token})

    assert response.status_code == 422, response.text
    assert response.json()["detail"]
    assert TOKEN not in response.text, response.text
    assert TOKEN not in caplog.text, caplog.text
    assert anemica.requests == []


# --- TECH-276 AC2, AC3, AC8: the models service takes, checks and forgets the token -----


def test_a_token_anemica_accepts_is_kept_and_video_is_offered_at_once(token_file):
    anemica = FakeAnemica(accepted=(TOKEN,))
    with _service(anemica, token_file, token=None) as service:
        before = service.get("/video/spec").json()
        kept = service.put("/video/token", json={"token": TOKEN})
        after = service.get("/video/spec").json()
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert before["offered"] is False, before
    assert kept.status_code == 200, kept.text
    assert (kept.json()["offered"], kept.json()["model"]) == (True, VIDEO_MODEL), kept.text
    assert (after["offered"], after["model"]) == (True, VIDEO_MODEL), after
    assert started.status_code == 200, started.text
    checked = anemica.requests[0]
    assert (checked.method, checked.url.path) == ("GET", f"/jobs/{NIL_JOB}")
    assert _sent_to_anemica_only(anemica, TOKEN)


def test_a_token_of_512_characters_is_kept(token_file):
    longest = "t" * 512
    anemica = FakeAnemica(accepted=(longest,))
    with _service(anemica, token_file, token=None) as service:
        kept = service.put("/video/token", json={"token": longest})
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert kept.status_code == 200, kept.text
    assert started.status_code == 200, started.text
    assert _sent_to_anemica_only(anemica, longest)


@pytest.mark.parametrize(("token", "down", "status", "anemica_asked"), [
    pytest.param(NEW_TOKEN, False, 502, True, id="anemica-refuses"),
    pytest.param("", False, 422, False, id="empty"),
    pytest.param(f"{NEW_TOKEN} x", False, 422, False, id="space"),
    pytest.param(f"{NEW_TOKEN}\n", False, 422, False, id="newline"),
    pytest.param("t" * 513, False, 422, False, id="513-characters"),
    pytest.param(NEW_TOKEN, True, 502, True, id="unreachable"),
])
def test_a_token_that_fails_the_check_is_not_kept_and_the_earlier_token_stays(
        token_file, token, down, status, anemica_asked):
    anemica = FakeAnemica(accepted=(TOKEN,), unreachable=down)
    with _service(anemica, token_file) as service:
        refused = service.put("/video/token", json={"token": token})
        asked = len(anemica.requests)
        anemica.unreachable = False
        spec = service.get("/video/spec").json()
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert refused.status_code == status, refused.text
    assert refused.json().get("detail"), refused.text
    assert (asked > 0) is anemica_asked, asked
    assert spec["offered"] is True, spec
    assert started.status_code == 200, started.text
    (posted,) = anemica.posted()
    assert posted.headers["authorization"] == f"Bearer {TOKEN}"


def test_removing_the_token_turns_video_off(token_file):
    anemica = FakeAnemica()
    with _service(anemica, token_file) as service:
        removed = service.delete("/video/token")
        spec = service.get("/video/spec").json()
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert removed.status_code == 200, removed.text
    assert removed.json()["offered"] is False
    assert removed.json()["reason"] == NO_TOKEN_REASON, removed.text
    assert (spec["offered"], spec["reason"]) == (False, NO_TOKEN_REASON), spec
    assert started.status_code == 503, started.text
    assert anemica.posted() == []
    assert TOKEN not in (token_file.read_text(encoding="utf-8") if token_file.exists() else "")


# --- TECH-276 AC4: the kept token survives a restart; only its owner can read the file --


def test_a_kept_token_is_used_by_the_next_models_service_and_only_its_owner_reads_it(
        token_file):
    anemica = FakeAnemica(accepted=(TOKEN,))
    with _service(anemica, token_file, token=None) as first:
        kept = first.put("/video/token", json={"token": TOKEN})

    with TestClient(create_models_app(_backend(anemica, token_file))) as restarted:
        spec = restarted.get("/video/spec").json()
        started = restarted.post("/video/films", json={"shots": [_shot()]})

    assert kept.status_code == 200, kept.text
    assert spec["offered"] is True, spec
    assert started.status_code == 200, started.text
    (posted,) = anemica.posted()
    assert posted.headers["authorization"] == f"Bearer {TOKEN}"
    assert token_file.is_file()
    assert stat.S_IMODE(token_file.stat().st_mode) & 0o077 == 0, oct(token_file.stat().st_mode)


# --- TECH-186 AC6: the video service is offered only with a token ---------------------


def test_the_video_spec_offers_the_video_service_when_it_is_set_up(token_file):
    with _service(FakeAnemica(), token_file) as service:
        response = service.get("/video/spec")

    assert response.status_code == 200, response.text
    assert response.json()["offered"] is True
    assert response.json()["model"] == VIDEO_MODEL


def test_without_the_video_service_the_spec_and_a_film_job_say_it_is_not_set_up(token_file):
    with _service(FakeAnemica(), token_file, token=None) as service:
        spec = service.get("/video/spec")
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert spec.status_code == 200, spec.text
    assert spec.json()["offered"] is False
    assert spec.json().get("reason") == NO_TOKEN_REASON, spec.text
    assert started.status_code == 503, started.text
    assert started.json()["detail"], started.text


def test_the_models_client_says_not_offered_when_the_models_service_cannot_be_reached():
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 111] Connection refused", request=request)

    spec = ModelsClient("http://modelsvc", transport=httpx.MockTransport(unreachable)).video_spec()

    assert spec.offered is False
    assert "cannot be reached" in (spec.reason or ""), spec.reason


# --- AC7: no per-clip video route -------------------------------------------------------


def test_the_models_service_has_no_per_clip_video_route():
    with TestClient(create_models_app(FakeBackend("mac"))) as service:
        response = service.post("/video/clip", json={
            "image": base64.b64encode(_jpeg()).decode(), "prompt": PROMPT, "seconds": 2.0})

    assert response.status_code == 404, response.text


# --- AC9: the models service refuses what anemica would refuse, before calling it ------


def test_the_models_service_passes_a_valid_film_job_to_anemica(token_file):
    anemica = FakeAnemica()
    pictures = (_jpeg(), _png())
    with _service(anemica, token_file) as service:
        response = service.post("/video/films", json={"shots": [
            _shot(pictures[0], seconds=3), _shot(pictures[1], prompt="the nets sway", seconds=8)]})

    assert response.status_code == 200, response.text
    assert response.json() == {"job": JOB}
    (posted,) = anemica.posted()
    assert posted.headers["authorization"] == f"Bearer {TOKEN}"
    sent = httpx.Response(200, content=posted.content).json()["shots"]
    assert [(base64.b64decode(shot["photo"]), shot["prompt"], shot["seconds"])
            for shot in sent] == [(pictures[0], PROMPT, 3), (pictures[1], "the nets sway", 8)]


def test_a_film_job_at_every_limit_is_accepted(token_file):
    anemica = FakeAnemica()
    shots = [_shot(seconds=6) for _ in range(40)]
    shots[0] = _shot(seconds=1)
    shots[1] = _shot(seconds=30)
    shots[2] = _shot(prompt="a" * 2000)
    shots[3] = _shot(_jpeg_of(2 * MIB))
    shots[4] = _shot(_png())
    with _service(anemica, token_file) as service:
        response = service.post("/video/films", json={"shots": shots})

    assert response.status_code == 200, response.text
    assert response.json() == {"job": JOB}
    (posted,) = anemica.posted()
    assert len(httpx.Response(200, content=posted.content).json()["shots"]) == 40


@pytest.mark.parametrize("shots", [
    pytest.param(list, id="no-shots"),
    pytest.param(lambda: [_shot() for _ in range(41)], id="41-shots"),
    pytest.param(lambda: [_shot(seconds=0)], id="zero-seconds"),
    pytest.param(lambda: [_shot(seconds=31)], id="31-seconds"),
    pytest.param(lambda: [_shot(prompt="")], id="empty-prompt"),
    pytest.param(lambda: [_shot(prompt="a" * 2001)], id="2001-character-prompt"),
    pytest.param(lambda: [_shot(encoded="@@ not base64 @@")], id="bad-base64"),
    pytest.param(lambda: [_shot(_gif())], id="gif"),
    pytest.param(lambda: [_shot(_jpeg_of(2 * MIB + 1))], id="photo-over-2-mib"),
    pytest.param(lambda: [_shot(_jpeg_of(3 * MIB // 2)) for _ in range(13)],
                 id="body-over-24-mib"),
])
def test_a_film_job_anemica_would_refuse_is_a_422_and_is_never_sent(token_file, shots):
    anemica = FakeAnemica()
    with _service(anemica, token_file) as service:
        response = service.post("/video/films", json={"shots": shots()})

    assert response.status_code == 422, response.text[:300]
    assert response.json()["detail"]
    assert anemica.requests == []
