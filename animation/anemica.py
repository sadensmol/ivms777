"""The anemica film job client of the `models` service (design §5.1, §11.2).

anemica animates a whole film on a rented GPU: `POST /jobs`, `GET /jobs/{id}`,
`GET /jobs/{id}/files/{name}` and `POST /jobs/{id}/cancel`, each with the caller token the
administrator gave in the app. The address is fixed in code (TECH-276). No reason this
module raises holds the token.
"""

import base64
import enum
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NewType

import httpx

logger = logging.getLogger(__name__)

JobId = NewType("JobId", str)

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
ANEMICA_URL = "https://anemica.sadensmol.com"
# Any well-formed job id: anemica checks the key before the route, so a key it accepts
# answers 404 for this job and a key it refuses answers 401.
CHECK_JOB = JobId("00000000-0000-0000-0000-000000000000")
START_TIMEOUT_S = 60.0
CALL_TIMEOUT_S = 15.0
CLIP_TIMEOUT_S = 120.0
_JOB_FILE = re.compile(r"shot-\d{2,}(\.mp4|-last\.png)")


class AnemicaFailed(RuntimeError):
    """anemica refused a call, failed it or could not be reached. The message is the
    reason the film page shows."""


class AnemicaFileMissing(AnemicaFailed):
    """anemica has no such file for the job."""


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
    # httpx logs every request at INFO with its full URL; keep the calls out of the log
    # (design §5.1).
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _job_id(job: str) -> JobId:
    if _UUID.fullmatch(job) is None:
        raise AnemicaFailed("The video service job id is not valid.")
    return JobId(job)


def _refusal(response: httpx.Response) -> AnemicaFailed:
    """The reason of a non-2xx anemica answer, from its status and its error only."""
    if response.status_code == 401:
        return AnemicaFailed("The video service refused this token (401).")
    try:
        error = response.json().get("error")
    except ValueError:
        error = None
    if isinstance(error, dict):
        return AnemicaFailed(f"The video service answered {response.status_code} "
                             f"({error.get('code', 'unknown')}): {error.get('message', '')}")
    return AnemicaFailed(f"The video service answered {response.status_code}.")


def _unreachable(exc: httpx.HTTPError | RuntimeError) -> AnemicaFailed:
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
        # A token change closes the replaced client; a call still on it raises RuntimeError.
        try:
            response = self._client.request(method, path, json=body, timeout=timeout)
        except (httpx.HTTPError, RuntimeError) as exc:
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
        response = self._call("GET", f"/jobs/{CHECK_JOB}", timeout=CALL_TIMEOUT_S)
        if response.status_code != 404:
            raise _refusal(response)

    def file(self, job: JobId, name: str) -> bytes:
        """One file of the job, a clip or a last frame (`GET /jobs/{id}/files/{name}`)."""
        if _JOB_FILE.fullmatch(name) is None:
            raise AnemicaFailed("The video service file name is not a clip or a last frame.")
        response = self._call("GET", f"/jobs/{_job_id(job)}/files/{name}",
                              timeout=CLIP_TIMEOUT_S)
        if response.status_code == 404:
            raise AnemicaFileMissing(f"The video service has no file {name} for this job.")
        if response.status_code != 200:
            raise _refusal(response)
        return response.content

    def cancel(self, job: JobId) -> None:
        """Cancel the job (`POST /jobs/{id}/cancel`); a job already finished counts as
        cancelled."""
        response = self._call("POST", f"/jobs/{_job_id(job)}/cancel", timeout=CALL_TIMEOUT_S)
        if response.status_code not in (200, 409):
            raise _refusal(response)
        logger.info("video service job %s cancelled", job)

    def close(self) -> None:
        self._client.close()

