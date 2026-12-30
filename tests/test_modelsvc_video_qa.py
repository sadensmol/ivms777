"""TECH-186 AC1, AC5, AC6, AC7, AC9: the models service's film job routes (design §5.1,
§11.2), the anemica client and the R2 reader behind them, and `ModelsClient` round-trip
against them. anemica and R2 are fakes at their HTTP contract (`httpx.MockTransport`).
TECH-216: the anemica address and caller token come from Settings, else the environment.
"""

import base64
import hashlib
import hmac
import io
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from animation.anemica import AnemicaClient, AnemicaFailed, FilmShot, JobId, R2Reader
from config import Settings
from inference.models_client import FilmShot as ClientShot
from inference.models_client import ModelsClient, VideoServiceStatus
from modelsvc.app import create_models_app
from modelsvc.backends import build_backend
from modelsvc.backends.composite import CompositeBackend
from modelsvc.backends.fake import FakeBackend
from modelsvc.video_service import PairSource, VideoPair, resolve_pair

JOB = "4f1d2c8e-6a3b-4c51-9d0e-2b7f8a9c1e55"
OTHER_JOB = "9b2e7d41-0c3a-4f6e-8a1d-5e4f3c2b1a09"
ANEMICA_HOST = "anemica-qa-secret-host.example.invalid"
ANEMICA_URL = f"https://{ANEMICA_HOST}"
API_KEY = "5f0c9a7e3b1d2468ace0bdf13579bdf02468ace13579bdf02468ace13579bdf0"
R2_HOST = "qa-secret-account-0123.r2.cloudflarestorage.example.invalid"
R2_ENDPOINT = f"https://{R2_HOST}"
BUCKET = "anemica-films"
ACCESS_KEY_ID = "QAREADONLYKEYID0123456789"
SECRET_ACCESS_KEY = "qa-r2-secret-access-key-0123456789abcdef"
SECRETS = (ANEMICA_HOST, API_KEY, R2_HOST, ACCESS_KEY_ID, SECRET_ACCESS_KEY)
CLIP_KEY = f"jobs/{JOB}/shot-01.mp4"
CLIP_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"qa clip of shot one" * 16
PROMPT = "the boat rocks gently as the morning light moves across the water"
VIDEO_MODEL = "anemica-wan2.2-i2v"
MIB = 1024 * 1024
SIGV4_AUTH = re.compile(
    r"AWS4-HMAC-SHA256 Credential=(?P<key_id>[^/]+)/(?P<date>\d{8})/auto/s3/aws4_request,"
    r" ?SignedHeaders=(?P<signed>[a-z0-9;-]+), ?Signature=(?P<signature>[0-9a-f]{64})")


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
    """anemica's job API: `POST /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`."""

    def __init__(self, *, job: dict | None = None, refuse: httpx.Response | None = None,
                 unreachable: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self._job = job if job is not None else _job()
        self._refuse = refuse
        self._unreachable = unreachable

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._unreachable:
            raise httpx.ConnectError(f"[Errno 111] Connection refused: {ANEMICA_URL}",
                                     request=request)
        if self._refuse is not None:
            return self._refuse
        if (request.method, request.url.path) == ("POST", "/jobs"):
            return httpx.Response(200, json=_job("queued", "queued", 0, clips=()))
        if (request.method, request.url.path) == ("GET", f"/jobs/{JOB}"):
            return httpx.Response(200, json=self._job)
        if (request.method, request.url.path) == ("POST", f"/jobs/{JOB}/cancel"):
            return httpx.Response(200, json={**self._job, "status": "cancelled"})
        return httpx.Response(404, json={"error": {"code": "not_found",
                                                   "message": "no such job"}})

    def posted(self) -> list[httpx.Request]:
        return [request for request in self.requests
                if (request.method, request.url.path) == ("POST", "/jobs")]


class FakeR2:
    """R2's S3 API for one bucket: a GET of a stored key answers its bytes."""

    def __init__(self, objects: dict[str, bytes] | None = None, *,
                 status: int | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._objects = objects if objects is not None else {CLIP_KEY: CLIP_BYTES}
        self._status = status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._status is not None:
            return httpx.Response(self._status, content=b"<Error><Code>AccessDenied</Code></Error>")
        key = request.url.path.removeprefix(f"/{BUCKET}/")
        if request.method == "GET" and key in self._objects:
            return httpx.Response(200, content=self._objects[key],
                                  headers={"content-type": "video/mp4"})
        return httpx.Response(404, content=b"<Error><Code>NoSuchKey</Code></Error>")


def _client(anemica: FakeAnemica) -> AnemicaClient:
    return AnemicaClient(ANEMICA_URL, API_KEY, transport=httpx.MockTransport(anemica))


def _reader(r2: FakeR2) -> R2Reader:
    return R2Reader(R2_ENDPOINT, BUCKET, ACCESS_KEY_ID, SECRET_ACCESS_KEY,
                    transport=httpx.MockTransport(r2))


def _service(anemica: FakeAnemica, r2: FakeR2) -> TestClient:
    return TestClient(create_models_app(CompositeBackend(
        embed=None, anemica=_client(anemica), r2=_reader(r2))))


def _raised(call: Callable[[], object]) -> BaseException | None:
    try:
        call()
    except (AnemicaFailed, httpx.HTTPError) as error:
        return error
    return None


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def _sigv4_signature(request: httpx.Request, secret: str, signed: str, date: str) -> str:
    """AWS Signature Version 4 of a GET, computed as AWS documents it."""
    names = signed.split(";")
    canonical_headers = "".join(
        f"{name}:{' '.join(request.headers[name].strip().split())}\n" for name in names)
    path, _, query = request.url.raw_path.decode().partition("?")
    canonical_query = "&".join(sorted(part for part in query.split("&") if part))
    canonical = "\n".join((request.method, path, canonical_query, canonical_headers, signed,
                           request.headers["x-amz-content-sha256"]))
    scope = f"{date}/auto/s3/aws4_request"
    to_sign = "\n".join(("AWS4-HMAC-SHA256", request.headers["x-amz-date"], scope,
                         hashlib.sha256(canonical.encode()).hexdigest()))
    key = _hmac(f"AWS4{secret}".encode(), date)
    for part in ("auto", "s3", "aws4_request"):
        key = _hmac(key, part)
    return hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()


def _holds_no_secret(text: str) -> bool:
    return not any(secret in text for secret in SECRETS)


# --- AC1: one film job, followed, collected and cancelled through the models service ---


def test_the_models_client_starts_follows_collects_and_cancels_a_film_job():
    anemica, r2 = FakeAnemica(), FakeR2()
    picture = _jpeg()
    with _service(anemica, r2) as service:
        models = ModelsClient("http://modelsvc", transport=service._transport)

        job = models.start_film([ClientShot(image=picture, prompt=PROMPT, seconds=6)])
        status = models.film_status(job)
        clip = models.film_clip(job, 0)
        models.cancel_film(job)

    assert job == JOB
    (posted,) = anemica.posted()
    (sent,) = httpx.Response(200, content=posted.content).json()["shots"]
    assert base64.b64decode(sent["photo"]) == picture
    assert (sent["prompt"], sent["seconds"]) == (PROMPT, 6)
    assert (status.status, status.stage, status.percent) == ("running", "making_clips", 50)
    assert status.error is None
    assert tuple(status.shots_ready) == (0,)
    assert clip == CLIP_BYTES
    assert [request.url.path for request in r2.requests] == [f"/{BUCKET}/{CLIP_KEY}"]
    assert ("POST", f"/jobs/{JOB}/cancel") in [
        (request.method, request.url.path) for request in anemica.requests]


def test_a_clip_anemica_has_not_saved_is_a_404_and_reads_nothing():
    anemica, r2 = FakeAnemica(), FakeR2()
    with _service(anemica, r2) as service:
        response = service.get(f"/video/films/{JOB}/clips/1")

    assert response.status_code == 404, response.text
    assert response.json()["detail"]
    assert r2.requests == []


@pytest.mark.parametrize("key", [
    pytest.param(f"jobs/{OTHER_JOB}/shot-01.mp4", id="another-job"),
    pytest.param(f"jobs/{JOB}/../../private/shot-01.mp4", id="path-traversal"),
    pytest.param(f"jobs/{JOB}/shot-01.mp4?x-id=DeleteObject", id="query"),
    pytest.param(f"jobs/{JOB}/notes.txt", id="not-a-clip"),
])
def test_a_clip_key_outside_the_job_is_refused_and_never_read(key):
    anemica, r2 = FakeAnemica(job=_job(clips=((1, key),))), FakeR2({key: CLIP_BYTES})
    with _service(anemica, r2) as service:
        response = service.get(f"/video/films/{JOB}/clips/0")

    assert response.status_code == 502, response.text
    assert r2.requests == []


@pytest.mark.parametrize("call", [
    pytest.param(lambda client: client.status(JobId("../jobs")), id="status"),
    pytest.param(lambda client: client.cancel(JobId(f"{JOB}/../../admin")), id="cancel"),
])
def test_a_job_id_that_is_not_a_uuid_never_reaches_anemica(call):
    anemica = FakeAnemica()

    raised = _raised(lambda: call(_client(anemica)))

    assert isinstance(raised, AnemicaFailed), raised
    assert anemica.requests == []


# --- AC5: the key and the token go only to anemica and R2, and nowhere else ------------


def test_the_anemica_client_sends_the_film_with_the_bearer_key():
    anemica = FakeAnemica()
    picture = _png()

    job = _client(anemica).start([FilmShot(photo=picture, prompt=PROMPT, seconds=12)])

    assert job == JOB
    (posted,) = anemica.posted()
    assert str(posted.url) == f"{ANEMICA_URL}/jobs"
    assert posted.headers["authorization"] == f"Bearer {API_KEY}"
    (sent,) = httpx.Response(200, content=posted.content).json()["shots"]
    assert (base64.b64decode(sent["photo"]), sent["prompt"], sent["seconds"]) == (
        picture, PROMPT, 12)


def test_the_r2_reader_signs_each_read_with_sigv4():
    r2 = FakeR2()

    clip = _reader(r2).read(CLIP_KEY)

    assert clip == CLIP_BYTES
    (request,) = r2.requests
    assert (request.method, str(request.url)) == ("GET", f"{R2_ENDPOINT}/{BUCKET}/{CLIP_KEY}")
    found = SIGV4_AUTH.fullmatch(request.headers.get("authorization", ""))
    assert found, request.headers.get("authorization")
    assert found["key_id"] == ACCESS_KEY_ID
    assert {"host", "x-amz-content-sha256", "x-amz-date"} <= set(found["signed"].split(";"))
    assert request.headers["x-amz-content-sha256"] == "UNSIGNED-PAYLOAD"
    assert re.fullmatch(rf"{found['date']}T\d{{6}}Z", request.headers["x-amz-date"])
    assert found["signature"] == _sigv4_signature(request, SECRET_ACCESS_KEY, found["signed"],
                                                  found["date"])
    assert all(SECRET_ACCESS_KEY not in value for value in request.headers.values())


def _start(client: AnemicaClient) -> object:
    return client.start([FilmShot(photo=_jpeg(), prompt=PROMPT, seconds=6)])


@pytest.mark.parametrize(("call", "named"), [
    pytest.param(lambda: _start(_client(FakeAnemica(refuse=httpx.Response(401, json={
        "error": {"code": "unauthorized", "message": "unknown API key"}})))),
        ("api key",), id="anemica-401"),
    pytest.param(lambda: _client(FakeAnemica(refuse=httpx.Response(500, json={
        "error": {"code": "internal_error", "message": "QA-INTERNAL"}}))).status(JobId(JOB)),
        ("internal_error", "QA-INTERNAL"), id="anemica-500"),
    pytest.param(lambda: _start(_client(FakeAnemica(unreachable=True))), (),
                 id="anemica-unreachable"),
    pytest.param(lambda: _reader(FakeR2(status=403)).read(CLIP_KEY), (), id="r2-403"),
    pytest.param(lambda: _reader(FakeR2({})).read(CLIP_KEY), (), id="r2-404"),
])
def test_no_failure_reason_or_log_line_holds_a_secret(caplog, call, named):
    caplog.set_level(logging.INFO)

    raised = _raised(call)

    assert isinstance(raised, AnemicaFailed), raised
    reason = str(raised)
    assert reason
    for fragment in named:
        assert fragment.lower() in reason.lower(), reason
    assert _holds_no_secret(reason), reason
    assert _holds_no_secret(caplog.text), caplog.text


def test_a_film_job_anemica_fails_is_a_502_whose_reason_holds_no_secret(caplog):
    caplog.set_level(logging.INFO)
    anemica = FakeAnemica(refuse=httpx.Response(500, json={
        "error": {"code": "internal_error", "message": "QA-INTERNAL"}}))
    with _service(anemica, FakeR2()) as service:
        response = service.post("/video/films", json={"shots": [_shot()]})

    assert response.status_code == 502, response.text
    assert response.json()["detail"]
    assert _holds_no_secret(response.text), response.text
    assert _holds_no_secret(caplog.text), caplog.text


# --- AC6: the video service is offered only with every secret set ----------------------


def test_anemica_is_ready_only_with_every_secret_set(tmp_path: Path):
    secrets = {"anemica_url": ANEMICA_URL, "anemica_api_key": API_KEY,
               "anemica_r2_endpoint": R2_ENDPOINT, "anemica_r2_access_key_id": ACCESS_KEY_ID,
               "anemica_r2_secret_access_key": SECRET_ACCESS_KEY}

    def ready(**changes: str | None) -> bool:
        return Settings(data_dir=tmp_path, **{**secrets, **changes}).anemica_ready

    assert ready() is True
    for name in secrets:
        assert ready(**{name: None}) is False, name
        assert ready(**{name: ""}) is False, name


def test_the_video_spec_offers_the_video_service_when_it_is_set_up():
    with _service(FakeAnemica(), FakeR2()) as service:
        response = service.get("/video/spec")

    assert response.status_code == 200, response.text
    assert response.json()["offered"] is True
    assert response.json()["model"] == VIDEO_MODEL


def test_without_the_video_service_the_spec_and_a_film_job_say_it_is_not_set_up():
    with TestClient(create_models_app(CompositeBackend(embed=None))) as service:
        spec = service.get("/video/spec")
        started = service.post("/video/films", json={"shots": [_shot()]})

    assert spec.status_code == 200, spec.text
    assert spec.json()["offered"] is False
    assert "not set up" in (spec.json().get("reason") or ""), spec.text
    assert started.status_code == 503, started.text
    assert "not set up" in started.json()["detail"], started.text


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


def test_the_models_service_passes_a_valid_film_job_to_anemica():
    anemica = FakeAnemica()
    pictures = (_jpeg(), _png())
    with _service(anemica, FakeR2()) as service:
        response = service.post("/video/films", json={"shots": [
            _shot(pictures[0], seconds=3), _shot(pictures[1], prompt="the nets sway", seconds=8)]})

    assert response.status_code == 200, response.text
    assert response.json() == {"job": JOB}
    (posted,) = anemica.posted()
    assert posted.headers["authorization"] == f"Bearer {API_KEY}"
    sent = httpx.Response(200, content=posted.content).json()["shots"]
    assert [(base64.b64decode(shot["photo"]), shot["prompt"], shot["seconds"])
            for shot in sent] == [(pictures[0], PROMPT, 3), (pictures[1], "the nets sway", 8)]


def test_a_film_job_at_every_limit_is_accepted():
    anemica = FakeAnemica()
    shots = [_shot(seconds=6) for _ in range(40)]
    shots[0] = _shot(seconds=1)
    shots[1] = _shot(seconds=30)
    shots[2] = _shot(prompt="a" * 2000)
    shots[3] = _shot(_jpeg_of(2 * MIB))
    shots[4] = _shot(_png())
    with _service(anemica, FakeR2()) as service:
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
def test_a_film_job_anemica_would_refuse_is_a_422_and_is_never_sent(shots):
    anemica = FakeAnemica()
    with _service(anemica, FakeR2()) as service:
        response = service.post("/video/films", json={"shots": shots()})

    assert response.status_code == 422, response.text[:300]
    assert response.json()["detail"]
    assert anemica.requests == []


# --- TECH-216: the anemica pair from Settings, else from the environment ----------------

SETTINGS_HOST = "anemica-settings-qa.example.invalid"
SETTINGS_URL = f"https://{SETTINGS_HOST}"
SETTINGS_TOKEN = "ak_live_qa_settings_caller_token_7Qf29xK4"
SETTINGS_HINT = "9xK4"
ENV_HINT = "bdf0"
SETTINGS_PAIR = {"url": SETTINGS_URL, "token": SETTINGS_TOKEN}
ENV_PAIR = (ANEMICA_URL, API_KEY)
NO_ENV_PAIR = (None, None)
HALF_ENV_PAIR = (ANEMICA_URL, None)
CLIP_STORE = {"anemica_r2_endpoint": R2_ENDPOINT, "anemica_r2_access_key_id": ACCESS_KEY_ID,
              "anemica_r2_secret_access_key": SECRET_ACCESS_KEY}
NO_CLIP_STORE = dict.fromkeys(CLIP_STORE)
HALF_CLIP_STORE = {**NO_CLIP_STORE, "anemica_r2_endpoint": R2_ENDPOINT}
FROM_SETTINGS = VideoPair(url=SETTINGS_URL, token=SETTINGS_TOKEN, source=PairSource.SETTINGS)
FROM_ENVIRONMENT = VideoPair(url=ANEMICA_URL, token=API_KEY, source=PairSource.ENVIRONMENT)
PAIR_SECRETS = (SETTINGS_HOST, SETTINGS_TOKEN, ANEMICA_HOST, API_KEY)


class FakeNetwork:
    """anemica at any address and the R2 bucket, behind every real httpx connection."""

    def __init__(self) -> None:
        self.anemica = FakeAnemica()
        self.r2 = FakeR2()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == R2_HOST:
            return self.r2(request)
        return self.anemica(request)

    def jobs_sent(self) -> list[tuple[str, str]]:
        return [(request.url.host, request.headers.get("authorization", ""))
                for request in self.anemica.posted()]


@pytest.fixture
def network(monkeypatch) -> FakeNetwork:
    fake = FakeNetwork()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda self, request: fake(request))
    return fake


def _pair_settings(data_dir: Path, *, env: tuple[str | None, str | None] = NO_ENV_PAIR,
                   clip_store: dict[str, str | None] = CLIP_STORE) -> Settings:
    url, token = env
    return Settings(data_dir=data_dir, profile="mac", use_fake_embedder=False,
                    anemica_url=url, anemica_api_key=token, **clip_store)


def _save_pair(settings: Settings, pair: dict[str, str]) -> None:
    settings.video_service_path.write_text(json.dumps(pair), encoding="utf-8")


def _built_service(settings: Settings) -> TestClient:
    return TestClient(create_models_app(build_backend(settings)))


def _models(service: TestClient) -> ModelsClient:
    return ModelsClient("http://modelsvc", transport=service._transport)


def _start_job(service: TestClient) -> httpx.Response:
    return service.post("/video/films", json={"shots": [_shot()]})


@pytest.mark.parametrize(("saved", "env", "expected"), [
    pytest.param(SETTINGS_PAIR, NO_ENV_PAIR, FROM_SETTINGS, id="settings-only"),
    pytest.param(None, ENV_PAIR, FROM_ENVIRONMENT, id="environment-only"),
    pytest.param(SETTINGS_PAIR, ENV_PAIR, FROM_SETTINGS, id="both-sources"),
    pytest.param(SETTINGS_PAIR, HALF_ENV_PAIR, FROM_SETTINGS, id="half-environment-pair"),
    pytest.param({"url": SETTINGS_URL}, ENV_PAIR, FROM_ENVIRONMENT,
                 id="settings-url-without-token"),
    pytest.param({"url": "", "token": SETTINGS_TOKEN}, ENV_PAIR, FROM_ENVIRONMENT,
                 id="settings-token-without-url"),
])
def test_the_pair_in_use_comes_whole_from_settings_else_from_the_environment(
        tmp_path, saved, env, expected):
    settings = _pair_settings(tmp_path, env=env)
    if saved is not None:
        _save_pair(settings, saved)

    assert resolve_pair(settings) == expected


def test_an_unreadable_settings_file_falls_back_to_the_environment_pair(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    settings = _pair_settings(tmp_path, env=ENV_PAIR)
    settings.video_service_path.write_text(
        f'{{"url": "{SETTINGS_URL}", "token": "{SETTINGS_TOKEN}"', encoding="utf-8")

    pair = resolve_pair(settings)

    assert pair == FROM_ENVIRONMENT
    assert SETTINGS_TOKEN not in caplog.text, caplog.text


@pytest.mark.parametrize("env", [
    pytest.param(NO_ENV_PAIR, id="settings-only"),
    pytest.param(ENV_PAIR, id="both-sources"),
    pytest.param(HALF_ENV_PAIR, id="half-environment-pair"),
])
def test_a_film_job_after_a_settings_save_goes_to_the_settings_pair(tmp_path, network, env):
    settings = _pair_settings(tmp_path, env=env)
    service = _built_service(settings)
    _save_pair(settings, SETTINGS_PAIR)

    response = _start_job(service)

    assert response.status_code == 200, response.text
    assert response.json() == {"job": JOB}
    assert network.jobs_sent() == [(SETTINGS_HOST, f"Bearer {SETTINGS_TOKEN}")]


def test_clear_sends_the_next_film_job_and_the_source_back_to_the_environment_pair(
        tmp_path, network, caplog):
    caplog.set_level(logging.DEBUG)
    settings = _pair_settings(tmp_path, env=ENV_PAIR)
    service = _built_service(settings)
    _save_pair(settings, SETTINGS_PAIR)
    first = _start_job(service)
    saved_source = _models(service).video_service().source

    settings.video_service_path.unlink()
    second = _start_job(service)
    cleared_source = _models(service).video_service().source

    assert (first.status_code, second.status_code) == (200, 200), (first.text, second.text)
    assert network.jobs_sent() == [(SETTINGS_HOST, f"Bearer {SETTINGS_TOKEN}"),
                                   (ANEMICA_HOST, f"Bearer {API_KEY}")]
    assert (saved_source, cleared_source) == ("settings", "environment")
    assert SETTINGS_TOKEN not in caplog.text and API_KEY not in caplog.text, caplog.text


def test_a_pair_change_closes_the_connections_of_the_replaced_client(
        tmp_path, network, monkeypatch):
    # The client of the replaced pair was dropped unclosed: each pair change leaked its pool.
    sent_by: dict[str, httpx.HTTPTransport] = {}
    closed: list[httpx.HTTPTransport] = []

    def handle(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        sent_by.setdefault(request.url.host, transport)
        return network(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.HTTPTransport, "close", lambda transport: closed.append(transport))
    settings = _pair_settings(tmp_path, env=ENV_PAIR)
    service = _built_service(settings)
    _save_pair(settings, SETTINGS_PAIR)
    first = _start_job(service)

    settings.video_service_path.unlink()
    second = _start_job(service)

    assert (first.status_code, second.status_code) == (200, 200), (first.text, second.text)
    assert [transport for transport in closed if transport is sent_by[SETTINGS_HOST]]
    assert not [transport for transport in closed if transport is sent_by[ANEMICA_HOST]]


@pytest.mark.parametrize(("saved", "env", "expected"), [
    pytest.param(SETTINGS_PAIR, ENV_PAIR,
                 {"source": "settings", "token_hint": SETTINGS_HINT, "clip_store": True},
                 id="settings"),
    pytest.param(None, ENV_PAIR,
                 {"source": "environment", "token_hint": ENV_HINT, "clip_store": True},
                 id="environment"),
    pytest.param(None, NO_ENV_PAIR, {"source": "none", "token_hint": None, "clip_store": True},
                 id="none"),
])
def test_the_video_service_names_the_source_and_the_last_4_token_characters_only(
        tmp_path, saved, env, expected):
    settings = _pair_settings(tmp_path, env=env)
    if saved is not None:
        _save_pair(settings, saved)
    service = _built_service(settings)

    response = service.get("/video/service")
    status = _models(service).video_service()

    assert response.status_code == 200, response.text
    assert response.json() == expected
    assert status == VideoServiceStatus(**expected)
    assert not any(secret in response.text for secret in PAIR_SECRETS), response.text


@pytest.mark.parametrize(("saved", "env", "clip_store", "expected"), [
    pytest.param(SETTINGS_PAIR, NO_ENV_PAIR, CLIP_STORE, (True, None), id="settings-pair"),
    pytest.param(None, NO_ENV_PAIR, CLIP_STORE, (False, "address_and_token"), id="no-pair"),
    pytest.param(None, HALF_ENV_PAIR, CLIP_STORE, (False, "address_and_token"),
                 id="half-environment-pair"),
    pytest.param(SETTINGS_PAIR, NO_ENV_PAIR, NO_CLIP_STORE, (False, "clip_store"),
                 id="no-clip-store"),
    pytest.param(None, ENV_PAIR, HALF_CLIP_STORE, (False, "clip_store"), id="half-clip-store"),
])
def test_the_video_spec_offers_make_video_or_names_the_missing_part(
        tmp_path, saved, env, clip_store, expected):
    settings = _pair_settings(tmp_path, env=env, clip_store=clip_store)
    service = _built_service(settings)
    if saved is not None:
        _save_pair(settings, saved)

    spec = _models(service).video_spec()

    assert (spec.offered, spec.missing) == expected, spec
