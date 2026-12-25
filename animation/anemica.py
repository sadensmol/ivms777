"""The anemica film job client and the R2 clip reader of the `models` service (design
§5.1, §11.2).

anemica animates a whole film on a rented GPU: `POST /jobs`, `GET /jobs/{id}` and
`POST /jobs/{id}/cancel`, each with this device's Bearer key. Its API serves no video:
each clip is read from anemica's R2 bucket with a read-only token. No reason this
module raises holds the address, the key or the token.
"""

import enum
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NewType

import httpx

JobId = NewType("JobId", str)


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


class AnemicaClient:
    def __init__(self, base_url: str, api_key: str,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._transport = transport

    def start(self, shots: Sequence[FilmShot]) -> JobId:
        """Start one film job (`POST /jobs`) and return its id."""
        return JobId("")

    def status(self, job: JobId) -> JobStatus:
        """The job's status, stage, percent, error and saved clips (`GET /jobs/{id}`)."""
        return JobStatus(id=job, status=JobState.QUEUED, stage=JobStage.QUEUED, percent=0,
                         error=None, clips=())

    def cancel(self, job: JobId) -> None:
        """Cancel the job (`POST /jobs/{id}/cancel`); a job already finished counts as
        cancelled."""


class R2Reader:
    def __init__(self, endpoint: str, bucket: str, access_key_id: str,
                 secret_access_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self._endpoint = endpoint
        self._bucket = bucket
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._transport = transport

    def read(self, key: str) -> bytes:
        """One object of the bucket, read with an AWS SigV4-signed GET."""
        return b""
