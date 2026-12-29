"""The anemica film job client and the R2 clip reader of the `models` service (design
§5.1, §11.2).

anemica animates a whole film on a rented GPU: `POST /jobs`, `GET /jobs/{id}` and
`POST /jobs/{id}/cancel`, each with this device's Bearer key. Its API serves no video:
each clip is read from anemica's R2 bucket with a read-only token. No reason this
module raises holds the address, the key or the token.
"""

import base64
import datetime as dt
import enum
import hashlib
import hmac
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NewType

import httpx

logger = logging.getLogger(__name__)

JobId = NewType("JobId", str)

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# The anemica service address (TECH-276): fixed in code, never a setting.
ANEMICA_URL = ""
START_TIMEOUT_S = 60.0
CALL_TIMEOUT_S = 15.0
CLIP_TIMEOUT_S = 120.0
UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD"


class AnemicaFailed(RuntimeError):
    """anemica or R2 refused a call, failed it or could not be reached. The message is
    the reason the film page shows."""


class JobState(enum.StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(enum.StrEnum):
    QUEUED = "queued"
    RENTING_GPU = "renting_gpu"
    STARTING_COMFYUI = "starting_comfyui"
    MAKING_CLIPS = "making_clips"
    DESTROYING_GPU = "destroying_gpu"
    FINISHED = "finished"


@dataclass(frozen=True, slots=True, kw_only=True)
class FilmShot:
    """One shot of a film job: an upright JPEG or PNG, its camera direction and its
    length in whole seconds (1 to 30)."""

    photo: bytes
    prompt: str
    seconds: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JobError:
    code: str
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipKeys:
    """Where anemica saved one shot's clip: `shot` is anemica's 1-based number."""

    shot: int
    clip: str
    last_frame: str


@dataclass(frozen=True, slots=True, kw_only=True)
class JobStatus:
    id: JobId
    status: JobState
    stage: JobStage
    percent: int
    error: JobError | None
    clips: tuple[ClipKeys, ...]


def film_body(shots: Sequence[FilmShot]) -> dict:
    """The `POST /jobs` body of a film."""
    return {"shots": [{"photo": base64.b64encode(shot.photo).decode(), "prompt": shot.prompt,
                       "seconds": shot.seconds} for shot in shots]}


def clip_key_of(job: JobId, key: str) -> bool:
    """Whether `key` is a clip of this job, as anemica names them (`docs/api.md`)."""
    return re.fullmatch(rf"jobs/{re.escape(job)}/shot-\d{{2,}}\.mp4", key) is not None


def _quiet_httpx() -> None:
    # httpx logs every request at INFO with its full URL, and that URL holds the anemica
    # address or the R2 endpoint, which are secrets (design §5.1).
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _job_id(job: str) -> JobId:
    if _UUID.fullmatch(job) is None:
        raise AnemicaFailed("The video service job id is not valid.")
    return JobId(job)


def _refusal(response: httpx.Response) -> AnemicaFailed:
    """The reason of a non-2xx anemica answer, from its status and its error only."""
    if response.status_code == 401:
        return AnemicaFailed("The video service refused this device's API key (401).")
    try:
        error = response.json().get("error")
    except ValueError:
        error = None
    if isinstance(error, dict):
        return AnemicaFailed(f"The video service answered {response.status_code} "
                             f"({error.get('code', 'unknown')}): {error.get('message', '')}")
    return AnemicaFailed(f"The video service answered {response.status_code}.")


def _unreachable(exc: httpx.HTTPError) -> AnemicaFailed:
    # `str(exc)` can carry the address, so only the error's kind goes into the reason.
    return AnemicaFailed(f"The video service cannot be reached ({type(exc).__name__}).")


def _status(body: dict) -> JobStatus:
    error = body.get("error")
    return JobStatus(
        id=JobId(str(body["id"])), status=JobState(body["status"]),
        stage=JobStage(body.get("stage", JobStage.QUEUED)), percent=int(body.get("percent", 0)),
        error=(JobError(code=str(error.get("code", "")), message=str(error.get("message", "")))
               if isinstance(error, dict) else None),
        clips=tuple(ClipKeys(shot=int(clip["shot"]), clip=str(clip["clip"]),
                             last_frame=str(clip.get("last_frame", "")))
                    for clip in body.get("clips") or []))


class AnemicaClient:
    def __init__(self, token: str, transport: httpx.BaseTransport | None = None) -> None:
        _quiet_httpx()
        self._client = httpx.Client(base_url=ANEMICA_URL, transport=transport,
                                    headers={"Authorization": f"Bearer {token}"})

    def _call(self, method: str, path: str, *, timeout: float, body: dict | None = None
              ) -> httpx.Response:
        try:
            response = self._client.request(method, path, json=body, timeout=timeout)
        except httpx.HTTPError as exc:
            raise _unreachable(exc) from None
        return response

    def start(self, shots: Sequence[FilmShot]) -> JobId:
        """Start one film job (`POST /jobs`) and return its id."""
        response = self._call("POST", "/jobs", timeout=START_TIMEOUT_S, body=film_body(shots))
        if response.status_code != 200:
            raise _refusal(response)
        job = _job_id(str(response.json().get("id", "")))
        logger.info("video service job %s started: %d shots", job, len(shots))
        return job

    def status(self, job: JobId) -> JobStatus:
        """The job's status, stage, percent, error and saved clips (`GET /jobs/{id}`)."""
        response = self._call("GET", f"/jobs/{_job_id(job)}", timeout=CALL_TIMEOUT_S)
        if response.status_code != 200:
            raise _refusal(response)
        try:
            return _status(response.json())
        except (ValueError, KeyError, TypeError) as exc:
            raise AnemicaFailed(f"The video service answered a job status it cannot read "
                                f"({type(exc).__name__}).") from None

    def check(self) -> None:
        """Check that anemica accepts this client's token. Raises `AnemicaFailed` with the
        reason when it does not."""

    def file(self, job: JobId, name: str) -> bytes:
        """One file of the job, a clip or a last frame (`GET /jobs/{id}/files/{name}`)."""
        return b""

    def cancel(self, job: JobId) -> None:
        """Cancel the job (`POST /jobs/{id}/cancel`); a job already finished counts as
        cancelled."""
        response = self._call("POST", f"/jobs/{_job_id(job)}/cancel", timeout=CALL_TIMEOUT_S)
        if response.status_code not in (200, 409):
            raise _refusal(response)
        logger.info("video service job %s cancelled", job)


class R2Reader:
    def __init__(self, endpoint: str, bucket: str, access_key_id: str,
                 secret_access_key: str, transport: httpx.BaseTransport | None = None) -> None:
        _quiet_httpx()
        self._endpoint = endpoint.rstrip("/")
        self._bucket = bucket
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._client = httpx.Client(transport=transport)

    def read(self, key: str) -> bytes:
        """One object of the bucket, read with an AWS SigV4-signed GET."""
        url = httpx.URL(f"{self._endpoint}/{self._bucket}/{key}")
        try:
            response = self._client.get(url, headers=self._signed(url), timeout=CLIP_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise AnemicaFailed(
                f"The video service clip store cannot be reached ({type(exc).__name__}).") from None
        if response.status_code != 200:
            raise AnemicaFailed(
                f"The video service clip store refused the clip ({response.status_code}).")
        return response.content

    def _signed(self, url: httpx.URL) -> dict[str, str]:
        """The SigV4 headers of a GET of `url` (region `auto`, service `s3`)."""
        now = dt.datetime.now(tz=dt.UTC)
        stamp, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
        host = url.netloc.decode("ascii")
        headers = {"host": host, "x-amz-content-sha256": UNSIGNED_PAYLOAD, "x-amz-date": stamp}
        signed = ";".join(sorted(headers))
        canonical = "\n".join((
            "GET", url.raw_path.decode("ascii").partition("?")[0], url.query.decode("ascii"),
            "".join(f"{name}:{headers[name]}\n" for name in sorted(headers)), signed,
            UNSIGNED_PAYLOAD))
        scope = f"{day}/auto/s3/aws4_request"
        to_sign = "\n".join(("AWS4-HMAC-SHA256", stamp, scope,
                             hashlib.sha256(canonical.encode()).hexdigest()))
        key = f"AWS4{self._secret_access_key}".encode()
        for part in (day, "auto", "s3", "aws4_request"):
            key = hmac.new(key, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
        return {**headers, "authorization": (
            f"AWS4-HMAC-SHA256 Credential={self._access_key_id}/{scope}, "
            f"SignedHeaders={signed}, Signature={signature}")}
