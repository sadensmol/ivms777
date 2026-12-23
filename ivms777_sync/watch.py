"""Watched-folder upload (design §3.2b, §14).

Each pass scans the roots, hashes the photos that held still since the last pass and
asks the app which bytes it lacks, one source path at a time. Only those bytes are
sent. The source folders are only read.
"""

import hashlib
import logging
import os
import stat
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import httpx

logger = logging.getLogger(__name__)

POLL_SECONDS = 2
_CHUNK_BYTES = 1024 * 1024

# The browser uploader's still-image list (web/static/upload.js IMAGE_PATTERN).
# Videos and every other file never qualify.
IMAGE_SUFFIXES = frozenset(
    {
        ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff",
        ".heic", ".heif", ".hif", ".avif", ".jxl", ".dng", ".cr2", ".cr3", ".nef", ".nrw",
        ".arw", ".sr2", ".srf", ".raf", ".orf", ".rw2", ".pef", ".raw", ".3fr", ".erf",
        ".kdc", ".mos", ".mrw", ".x3f", ".gpr",
    }
)  # fmt: skip


class WatchError(Exception):
    pass


class LoginRequired(WatchError):
    def __init__(self, stage: str) -> None:
        super().__init__(f"{stage}: the app asks to log in (401)")
        self.stage = stage


class AccessRefused(WatchError):
    def __init__(self, stage: str) -> None:
        super().__init__(f"{stage}: the app refused access for this account (403 forbidden)")
        self.stage = stage


class UnexpectedAnswer(WatchError):
    def __init__(self, stage: str) -> None:
        super().__init__(f"{stage}: the answer is not from an ivms777 app; check --url")
        self.stage = stage


class _PassFailed(WatchError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class _Signature:
    device: int
    inode: int
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Photo:
    path: Path
    rel_path: str
    signature: _Signature


@dataclass(frozen=True, slots=True, kw_only=True)
class _HashedPhoto:
    photo: _Photo
    content_hash: str


def _signature(details: os.stat_result) -> _Signature:
    return _Signature(
        device=details.st_dev,
        inode=details.st_ino,
        size=details.st_size,
        mtime_ns=details.st_mtime_ns,
    )


class Watcher:
    def __init__(self, roots: Sequence[Path], client: httpx.Client) -> None:
        self._roots = list(dict.fromkeys(Path(root).resolve() for root in roots))
        self._client = client
        self._seen: dict[Path, _Signature] = {}
        self._settled: dict[Path, _Signature] = {}
        self._unsendable: set[Path] = set()
        self._unreadable: set[str] = set()
        self._open_receipts: list[int] = []
        self._sent = 0

    def poll(self) -> int:
        self._sent = 0
        try:
            for upload_id in list(self._open_receipts):
                self._close_receipt(upload_id)
            ready = [(root, self._scan(root)) for root in self._roots]
            for root, photos in ready:
                hashed = self._hash(root.name, photos)
                if hashed:
                    self._upload(root.name, hashed)
        except _PassFailed as failure:
            logger.warning("%s; pending photos wait for the next pass", failure)
        return self._sent

    def run(self) -> None:
        logger.info(
            "waiting for new photos in %d folder(s), checking every %d s; press Ctrl-C to stop",
            len(self._roots),
            POLL_SECONDS,
        )
        while True:
            self.poll()
            time.sleep(POLL_SECONDS)

    def _scan(self, root: Path) -> list[_Photo]:
        observed: dict[Path, _Photo] = {}

        def unreadable(error: OSError) -> None:
            if str(error.filename) not in self._unreadable:
                logger.warning("scan %s: cannot read a folder: %s", root.name, error)
                self._unreadable.add(str(error.filename))

        for folder, _, names in root.walk(follow_symlinks=False, on_error=unreadable):
            for name in sorted(names):
                path = folder / name
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                try:
                    details = path.lstat()
                except OSError as error:
                    logger.warning("scan %s: cannot read %s: %s", root.name, path, error)
                    continue
                if not stat.S_ISREG(details.st_mode) or details.st_size == 0:
                    continue
                rel_path = f"{root.name}/{path.relative_to(root).as_posix()}"
                try:
                    rel_path.encode("utf-8")
                except UnicodeEncodeError:
                    if path not in self._unsendable:
                        logger.warning(
                            "scan %s: %r is not a UTF-8 name; it is skipped", root.name, rel_path
                        )
                        self._unsendable.add(path)
                    continue
                observed[path] = _Photo(path=path, rel_path=rel_path, signature=_signature(details))
        ready = [
            photo
            for path, photo in sorted(observed.items())
            if self._seen.get(path) == photo.signature
            and self._settled.get(path) != photo.signature
        ]
        for path in [path for path in self._seen if path.is_relative_to(root)]:
            if path not in observed:
                del self._seen[path]
                self._settled.pop(path, None)
        self._seen.update({path: photo.signature for path, photo in observed.items()})
        level = logging.INFO if ready else logging.DEBUG
        logger.log(level, "scan %s: %d photo(s), %d ready", root.name, len(observed), len(ready))
        return ready

    def _hash(self, label: str, photos: list[_Photo]) -> list[_HashedPhoto]:
        hashed = []
        for done, photo in enumerate(photos, start=1):
            content_hash = self._content_hash(photo)
            if content_hash is not None:
                hashed.append(_HashedPhoto(photo=photo, content_hash=content_hash))
            logger.info(
                "hash %s: %d/%d (%d%%)", label, done, len(photos), done * 100 // len(photos)
            )
        return hashed

    def _content_hash(self, photo: _Photo) -> str | None:
        digest = hashlib.sha256()
        try:
            with photo.path.open("rb") as source:
                if _signature(os.fstat(source.fileno())) != photo.signature:
                    logger.info("hash: %s changed; it waits until it holds still", photo.rel_path)
                    return None
                while chunk := source.read(_CHUNK_BYTES):
                    digest.update(chunk)
                if _signature(os.fstat(source.fileno())) != photo.signature:
                    logger.info("hash: %s changed; it waits until it holds still", photo.rel_path)
                    return None
        except OSError as error:
            logger.warning("hash: cannot read %s yet: %s", photo.rel_path, error)
            return None
        return digest.hexdigest()

    def _upload(self, label: str, photos: list[_HashedPhoto]) -> None:
        response = self._post("start", "/api/upload/start", json={"root_label": label})
        upload_id = self._field("start", response, "upload_id")
        if not isinstance(upload_id, int):
            raise UnexpectedAnswer("start")
        self._open_receipts.append(upload_id)
        try:
            for done, item in enumerate(photos, start=1):
                self._offer(upload_id, item)
                logger.info(
                    "upload %s: %d/%d (%d%%)", label, done, len(photos), done * 100 // len(photos)
                )
        except _PassFailed:
            self._close_receipt(upload_id)
            raise
        self._finish(upload_id)

    def _offer(self, upload_id: int, item: _HashedPhoto) -> None:
        photo = item.photo
        response = self._post(
            "probe",
            "/api/upload/probe",
            json={
                "upload_id": upload_id,
                "files": [{"hash": item.content_hash, "rel_path": photo.rel_path}],
            },
        )
        if response.is_client_error:
            logger.warning(
                "probe: the app refused %s (%d); it is skipped until it changes",
                photo.rel_path,
                response.status_code,
            )
            self._settled[photo.path] = photo.signature
            return
        needed = self._field("probe", response, "needed")
        if not isinstance(needed, list):
            raise UnexpectedAnswer("probe")
        if item.content_hash not in needed:
            self._settled[photo.path] = photo.signature
            return
        try:
            with photo.path.open("rb") as source:
                if _signature(os.fstat(source.fileno())) != photo.signature:
                    logger.info(
                        "upload: %s changed after hashing; it waits for the next pass",
                        photo.rel_path,
                    )
                    return
                response = self._post(
                    "upload",
                    "/api/upload/file",
                    data={
                        "upload_id": str(upload_id),
                        "rel_path": photo.rel_path,
                        "content_hash": item.content_hash,
                    },
                    files={"file": (photo.path.name, source, "application/octet-stream")},
                )
        except OSError as error:
            logger.warning("upload: cannot read %s yet: %s", photo.rel_path, error)
            return
        if response.status_code == 415:
            logger.warning(
                "upload: the app cannot open %s as a photo; it is skipped until it changes",
                photo.rel_path,
            )
            self._settled[photo.path] = photo.signature
            return
        if response.status_code == 422:
            logger.warning(
                "upload: %s arrived with different bytes; it is hashed again next pass",
                photo.rel_path,
            )
            return
        # A 404 means the receipt is gone, not that this photo is refused.
        if response.is_client_error and response.status_code != 404:
            logger.warning(
                "upload: the app refused %s (%d); it is skipped until it changes",
                photo.rel_path,
                response.status_code,
            )
            self._settled[photo.path] = photo.signature
            return
        self._checked("upload", response)
        self._settled[photo.path] = photo.signature
        self._sent += 1

    def _finish(self, upload_id: int) -> None:
        response = self._post("finish", "/api/upload/finish", json={"upload_id": upload_id})
        if response.is_client_error:
            logger.warning(
                "finish: the app refused receipt %d (%d); it is dropped",
                upload_id,
                response.status_code,
            )
        else:
            self._checked("finish", response)
        self._open_receipts.remove(upload_id)

    def _close_receipt(self, upload_id: int) -> None:
        try:
            self._finish(upload_id)
        except _PassFailed as failure:
            logger.warning("%s; receipt %d is finished on a later pass", failure, upload_id)

    def _post(
        self,
        stage: str,
        url: str,
        *,
        json: dict[str, object] | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, BinaryIO, str]] | None = None,
    ) -> httpx.Response:
        try:
            response = self._client.post(url, json=json, data=data, files=files)
        except httpx.TransportError as error:
            raise _PassFailed(f"{stage}: cannot reach the app: {error}") from error
        if response.status_code == 401:
            raise LoginRequired(stage)
        if response.status_code == 403:
            raise AccessRefused(stage)
        return response

    def _field(self, stage: str, response: httpx.Response, name: str) -> object:
        try:
            body = self._checked(stage, response).json()
        except ValueError as error:
            raise UnexpectedAnswer(stage) from error
        if not isinstance(body, dict) or name not in body:
            raise UnexpectedAnswer(stage)
        field: object = body[name]
        return field

    def _checked(self, stage: str, response: httpx.Response) -> httpx.Response:
        if not response.is_success:
            raise _PassFailed(f"{stage}: the app answered {response.status_code}: {response.text}")
        return response
