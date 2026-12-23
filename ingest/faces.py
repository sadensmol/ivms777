"""The `faces` stage (design §8): find the faces of a photo through the models service,
store them, and put each new face into the closest face group (§6).

Clustering is the nearest group by mean vector: a face joins the group whose mean is
closest when the cosine similarity reaches the match threshold, else it starts a new
group. A pinned face (moved by the owner) never moves.
"""

import io
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import numpy as np
from PIL import Image, ImageOps

from inference.models_client import DetectedFace, ModelsClient
from ingest.jobs import defer, enqueue, reprocess_one
from ingest.worker import Preempted, StageHandler
from models.catalog import ModelEntry
from storage.base import Storage

# Vectors are stored as float32, so a similarity computed from them carries float32
# rounding: a face exactly at the threshold must not fall just under it.
_SIMILARITY_TOLERANCE = 1e-6
_VECTOR_DTYPE = "<f4"
# The box overlap (intersection over union) at which a new face is an old face found again.
_FOUND_AGAIN_IOU = 0.5


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupMean:
    group_id: int
    mean: tuple[float, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class FaceStageParams:
    match_threshold: float
    input_edge: int


def face_scan(entry: ModelEntry) -> str:
    """The stamp of the face detection settings `entry` declares (§4.1)."""
    return (f"{entry.key}@{entry.source.revision}/{entry.input_edge}/{entry.score_floor}"
            f"/{entry.min_face_px}")


def backfill_faces(conn: sqlite3.Connection, scan: str | None) -> int:
    """Queue a `faces` job for every photo that has none, and queue again, once, every
    photo whose `faces_scan` stamp is not `scan`; each queued photo gets the stamp. With
    no `scan` (no face model) only missing jobs are queued. Returns the number queued."""
    missing = [row["id"] for row in conn.execute(
        "SELECT p.id FROM photos p WHERE p.media_type = 'image' AND NOT EXISTS"
        " (SELECT 1 FROM jobs j WHERE j.photo_id = p.id AND j.stage = 'faces')"
    )]
    for photo_id in missing:
        enqueue(conn, photo_id, "faces")
    if scan is None:
        return len(missing)
    stale = [row["id"] for row in conn.execute(
        "SELECT id FROM photos WHERE media_type = 'image' AND faces_scan IS NOT ?", (scan,)
    )]
    for photo_id in stale:
        reprocess_one(conn, photo_id, "faces")
        conn.execute("UPDATE photos SET faces_scan = ? WHERE id = ?", (scan, photo_id))
    return len({*missing, *stale})


def nearest_group(
    vector: Sequence[float], groups: Sequence[GroupMean], threshold: float
) -> int | None:
    """The id of the group whose mean is closest to `vector` with cosine similarity at
    or above `threshold`; None when no group qualifies."""
    face = np.asarray(vector, dtype=np.float64)
    face_norm = float(np.linalg.norm(face))
    if face_norm == 0.0:
        return None
    best_id: int | None = None
    best_similarity = threshold - _SIMILARITY_TOLERANCE
    for group in groups:
        mean = np.asarray(group.mean, dtype=np.float64)
        mean_norm = float(np.linalg.norm(mean))
        if mean.shape != face.shape or mean_norm == 0.0:
            continue
        similarity = float(face @ mean) / (face_norm * mean_norm)
        if similarity >= best_similarity:
            best_id, best_similarity = group.group_id, similarity
    return best_id


def assign_to_group(conn: sqlite3.Connection, face_id: int, threshold: float) -> int | None:
    """Put one unpinned face into its nearest group of the photo's owner, or into a new
    group. Returns the group id; None when the face is pinned or missing."""
    face = conn.execute(
        "SELECT f.vector, f.pinned, p.owner_id FROM faces f JOIN photos p ON p.id = f.photo_id"
        " WHERE f.id = ?",
        (face_id,),
    ).fetchone()
    if face is None or face["pinned"]:
        return None
    owner_id = face["owner_id"]
    group_id = nearest_group(
        np.frombuffer(face["vector"], dtype=_VECTOR_DTYPE).tolist(),
        _group_means(conn, owner_id, face_id),
        threshold,
    )
    if group_id is None:
        group_id = int(
            conn.execute(
                "INSERT INTO face_groups(owner_id, created_at) VALUES (?, ?)",
                (owner_id, datetime.now(UTC).isoformat()),
            ).lastrowid
        )
    conn.execute("UPDATE faces SET group_id = ? WHERE id = ?", (group_id, face_id))
    return group_id


def _group_means(conn: sqlite3.Connection, owner_id: int, face_id: int) -> list[GroupMean]:
    members: dict[int, list[np.ndarray]] = {}
    for row in conn.execute(
        "SELECT f.group_id, f.vector FROM faces f JOIN face_groups g ON g.id = f.group_id"
        " WHERE g.owner_id = ? AND f.id != ?",
        (owner_id, face_id),
    ):
        members.setdefault(row["group_id"], []).append(
            np.frombuffer(row["vector"], dtype=_VECTOR_DTYPE)
        )
    means: list[GroupMean] = []
    for group_id, vectors in members.items():
        if len({v.shape for v in vectors}) != 1:
            continue
        means.append(GroupMean(group_id=group_id, mean=tuple(np.mean(vectors, axis=0).tolist())))
    return means


def _upright_image(original: bytes, input_edge: int) -> bytes:
    with Image.open(io.BytesIO(original)) as image:
        image.load()
        upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.thumbnail((input_edge, input_edge))
    buffer = io.BytesIO()
    upright.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _store_faces(
    conn: sqlite3.Connection, photo_id: int, faces: Sequence[DetectedFace], threshold: float
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute("BEGIN IMMEDIATE")
    try:
        old = {row["id"]: tuple(row)[1:] for row in conn.execute(
            "SELECT id, box_x, box_y, box_w, box_h FROM faces WHERE photo_id = ?", (photo_id,)
        )}
        for face in faces:
            found_again = _found_again(face.box, old)
            if found_again is not None:
                del old[found_again]
                conn.execute(
                    "UPDATE faces SET box_x = ?, box_y = ?, box_w = ?, box_h = ?, score = ?,"
                    " vector = ?, model = ? WHERE id = ?",
                    (*face.box, face.score,
                     np.asarray(face.vector, dtype=_VECTOR_DTYPE).tobytes(), face.model,
                     found_again),
                )
                continue
            face_id = int(
                conn.execute(
                    "INSERT INTO faces(photo_id, box_x, box_y, box_w, box_h, score, vector, model,"
                    " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        photo_id,
                        *face.box,
                        face.score,
                        np.asarray(face.vector, dtype=_VECTOR_DTYPE).tobytes(),
                        face.model,
                        now,
                    ),
                ).lastrowid
            )
            assign_to_group(conn, face_id, threshold)
        conn.executemany("DELETE FROM faces WHERE id = ?", [(face_id,) for face_id in old])
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _found_again(
    box: Sequence[float], old: dict[int, tuple[float, float, float, float]]
) -> int | None:
    """The id of the old face whose box overlaps `box` most, at an intersection over
    union of `_FOUND_AGAIN_IOU` or more; None when none does."""
    x, y, w, h = box
    best_id: int | None = None
    best_overlap = _FOUND_AGAIN_IOU
    for face_id, (old_x, old_y, old_w, old_h) in old.items():
        width = max(0.0, min(x + w, old_x + old_w) - max(x, old_x))
        height = max(0.0, min(y + h, old_y + old_h) - max(y, old_y))
        common = width * height
        union = w * h + old_w * old_h - common
        if union > 0 and common / union >= best_overlap:
            best_id, best_overlap = face_id, common / union
    return best_id


class FacesDeferred(Preempted):
    """The models service is down, so the `faces` stage stops for this pass (§8).

    It is a `Preempted` so `drain` returns the claimed job to pending without counting
    an attempt and stops the stage, exactly as for an interactive yield."""


def _is_outage(error: httpx.HTTPError) -> bool:
    # A ReadTimeout or a 500 can belong to one image, so it fails that job instead: a
    # deferred job is claimed first again, and one poison photo would stop the stage.
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        return True
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 503


def faces_handler(
    originals: Storage, client: ModelsClient, params: FaceStageParams
) -> StageHandler:
    """The `faces` stage: send the original, upright and shrunk to the face model's input
    edge, to `POST /faces/detect`, then replace the photo's faces and group each one.

    A models-service outage (a connect error or connect timeout, a 503) keeps the job
    pending with no attempt counted and raises `FacesDeferred`, which stops the stage for
    this pass. Any other error — a 500 or a read timeout on this image, a refused image
    (4xx), an unreadable original — raises as is and fails the attempt."""

    def handle(conn: sqlite3.Connection, photo_id: int) -> None:
        row = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()
        image = _upright_image(originals.read(row["storage_key"]), params.input_edge)
        try:
            faces = client.detect_faces(image)
        except httpx.HTTPError as error:
            if not _is_outage(error):
                raise
            defer(conn, photo_id, "faces", str(error))
            raise FacesDeferred(str(error)) from error
        _store_faces(conn, photo_id, faces, params.match_threshold)

    return handle
