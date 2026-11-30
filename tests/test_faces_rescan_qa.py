"""TECH-55: a photo is scanned for faces again when the declared detection settings
change (design §4.1, §8), and a new scan keeps each face it finds again with its group,
its name and its "Not this person" pin (§6). A fake models client; no model."""

import dataclasses
import io
from collections.abc import Callable

import pytest
from PIL import Image

from inference.models_client import DetectedFace
from ingest.faces import FaceStageParams, backfill_faces, face_scan, faces_handler
from ingest.jobs import enqueue, reprocess_one
from ingest.people import people_in_photos
from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab
from ingest.worker import drain
from models.catalog import ModelEntry, face_model_for
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from web.app import VOCAB_PATH
from web.deps import build_context

OLD_SCAN = "buffalo-l@old/640/0.7/32"
CURRENT_SCAN = "buffalo-l@new/1280/0.7/32"
MODEL = "buffalo-l@d09715916a0778919a770c343533641e250b8699"
PARAMS = FaceStageParams(match_threshold=0.5, input_edge=1280)
NEW_SCORE = 0.77
OWNER = 1


def _basis(index: int) -> tuple[float, ...]:
    return tuple(1.0 if i == index else 0.0 for i in range(512))


def _detected(box: tuple[float, float, float, float], index: int) -> DetectedFace:
    return DetectedFace(box=box, score=NEW_SCORE, vector=_basis(index), model=MODEL)


class _FaceClient:
    """`ModelsClient.detect_faces` alone: answers one reply per call, in order."""

    def __init__(self, *replies: list[DetectedFace]) -> None:
        self.replies = list(replies)

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        return self.replies.pop(0)


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), "gray").save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def originals(tmp_path):
    return LocalStorage(tmp_path / "orig")


def _photo_with_original(conn, originals, content_hash: str) -> int:
    photo_id = add_photo(conn, content_hash=content_hash)
    key = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]
    originals.write(key, _jpeg())
    return photo_id


def _scanned_photo(conn, content_hash: str, scan: str | None, status: str = "done") -> int:
    photo_id = add_photo(conn, content_hash=content_hash, faces_scan=scan)
    enqueue(conn, photo_id, "faces")
    conn.execute(
        "UPDATE jobs SET status = ?, attempts = ? WHERE photo_id = ? AND stage = 'faces'",
        (status, 3 if status == "failed" else 1, photo_id),
    )
    return photo_id


def _job(conn, photo_id):
    return conn.execute(
        "SELECT status, attempts FROM jobs WHERE photo_id = ? AND stage = 'faces'", (photo_id,)
    ).fetchone()


def _stamp(conn, photo_id) -> str | None:
    return conn.execute("SELECT faces_scan FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]


def _rescan(conn, originals, client, photo_id) -> None:
    reprocess_one(conn, photo_id, "faces")
    drain(conn, {"faces": faces_handler(originals, client, PARAMS)}, ("faces",))


def _faces(conn, photo_id):
    return conn.execute(
        "SELECT id, box_x, box_y, box_w, box_h, score, model, group_id, pinned FROM faces"
        " WHERE photo_id = ? ORDER BY id",
        (photo_id,),
    ).fetchall()


# AC1 — a photo scanned with other settings is queued again, once.


def test_a_photo_scanned_before_the_stamp_existed_is_queued_again(conn):
    photo = _scanned_photo(conn, "b1", None)

    queued = backfill_faces(conn, CURRENT_SCAN)

    job = _job(conn, photo)
    assert queued == 1
    assert (job["status"], job["attempts"]) == ("pending", 0)
    assert _stamp(conn, photo) == CURRENT_SCAN


def test_a_photo_scanned_with_old_settings_is_queued_again_once(conn):
    stale = _scanned_photo(conn, "b2", OLD_SCAN)
    current = _scanned_photo(conn, "b3", CURRENT_SCAN)

    first = backfill_faces(conn, CURRENT_SCAN)
    conn.execute("UPDATE jobs SET status = 'done' WHERE photo_id = ? AND stage = 'faces'", (stale,))
    second = backfill_faces(conn, CURRENT_SCAN)

    assert (first, second) == (1, 0)
    assert _job(conn, stale)["status"] == "done"
    assert _job(conn, current)["status"] == "done"
    assert _stamp(conn, stale) == CURRENT_SCAN
    assert _stamp(conn, current) == CURRENT_SCAN


def test_a_failed_job_with_old_settings_starts_its_attempts_again(conn):
    photo = _scanned_photo(conn, "b4", OLD_SCAN, status="failed")

    backfill_faces(conn, CURRENT_SCAN)

    job = _job(conn, photo)
    assert (job["status"], job["attempts"]) == ("pending", 0)
    assert _stamp(conn, photo) == CURRENT_SCAN


def test_a_new_photo_gets_the_stamp_when_its_first_job_is_queued(conn):
    photo = add_photo(conn, content_hash="b5")

    assert backfill_faces(conn, CURRENT_SCAN) == 1

    assert _job(conn, photo)["status"] == "pending"
    assert _stamp(conn, photo) == CURRENT_SCAN


def test_a_worker_pass_queues_again_a_photo_scanned_before_the_stamp(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_context(settings)
    photo = _photo_with_original(ctx.conn, ctx.originals, "ce" * 32)
    enqueue(ctx.conn, photo, "faces")
    ctx.conn.execute(
        "UPDATE jobs SET status = 'done' WHERE photo_id = ? AND stage = 'faces'", (photo,)
    )
    enqueue(ctx.conn, photo, "thumbnail")

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    stamp = _stamp(ctx.conn, photo)
    assert _job(ctx.conn, photo)["status"] == "pending"
    assert stamp is not None and stamp != ""


# AC2 — the stamp names every detection setting.


def test_the_stamp_names_the_model_its_revision_and_the_detection_settings():
    entry = face_model_for("mac")
    assert entry is not None

    stamp = face_scan(entry)

    for part in ("buffalo-l", "d09715916a0778919a770c343533641e250b8699", "1280", "0.7", "32"):
        assert part in stamp


def _with_revision(entry: ModelEntry, revision: str) -> ModelEntry:
    return dataclasses.replace(entry, source=dataclasses.replace(entry.source, revision=revision))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda e: dataclasses.replace(e, key="buffalo-s"), id="model"),
        pytest.param(lambda e: _with_revision(e, "0" * 40), id="revision"),
        pytest.param(lambda e: dataclasses.replace(e, input_edge=640), id="input-edge"),
        pytest.param(lambda e: dataclasses.replace(e, score_floor=0.6), id="score-floor"),
        pytest.param(lambda e: dataclasses.replace(e, min_face_px=24), id="min-face"),
    ],
)
def test_a_change_of_one_detection_setting_changes_the_stamp(
    change: Callable[[ModelEntry], ModelEntry],
) -> None:
    entry = face_model_for("mac")
    assert entry is not None

    assert face_scan(change(entry)) != face_scan(entry)


# AC3 — a new scan keeps a face it finds again.


def test_a_rescan_keeps_a_face_found_again_with_its_group_name_and_pin(conn, originals):
    photo = _photo_with_original(conn, originals, "d1" * 32)
    ann = add_person(conn, name="Ann")
    ann_group = add_face_group(conn, person_id=ann)
    other_group = add_face_group(conn)
    kept = add_face(
        conn,
        photo_id=photo,
        group_id=ann_group,
        vector=_basis(0),
        box=(0.1, 0.1, 0.2, 0.2),
        pinned=True,
    )
    lost = add_face(
        conn, photo_id=photo, group_id=other_group, vector=_basis(1), box=(0.6, 0.6, 0.2, 0.2)
    )
    client = _FaceClient(
        [_detected((0.11, 0.1, 0.2, 0.2), 0), _detected((0.4, 0.75, 0.05, 0.05), 2)]
    )

    _rescan(conn, originals, client, photo)

    rows = {row["id"]: row for row in _faces(conn, photo)}
    assert len(rows) == 2
    assert lost not in rows
    assert kept in rows
    found_again = rows[kept]
    assert (found_again["group_id"], found_again["pinned"]) == (ann_group, 1)
    assert (found_again["box_x"], found_again["score"]) == pytest.approx((0.11, NEW_SCORE))
    assert found_again["model"] == MODEL
    [added] = [row for face_id, row in rows.items() if face_id != kept]
    assert added["group_id"] is not None
    assert people_in_photos(conn, OWNER, [photo]) == {photo: ["Ann"]}


def test_an_unpinned_face_found_again_keeps_its_group_when_its_vector_moves(conn, originals):
    photo = _photo_with_original(conn, originals, "d2" * 32)
    ann = add_person(conn, name="Ann")
    ann_group = add_face_group(conn, person_id=ann)
    kept = add_face(
        conn, photo_id=photo, group_id=ann_group, vector=_basis(0), box=(0.2, 0.2, 0.3, 0.3)
    )
    elsewhere = add_photo(conn, content_hash="d3")
    bob_group = add_face_group(conn, person_id=add_person(conn, name="Bob"))
    add_face(conn, photo_id=elsewhere, group_id=bob_group, vector=_basis(5))
    client = _FaceClient([_detected((0.21, 0.2, 0.3, 0.3), 5)])

    _rescan(conn, originals, client, photo)

    rows = _faces(conn, photo)
    assert [(row["id"], row["group_id"]) for row in rows] == [(kept, ann_group)]


def test_a_face_at_exactly_half_overlap_is_found_again(conn, originals):
    photo = _photo_with_original(conn, originals, "d4" * 32)
    group = add_face_group(conn)
    kept = add_face(
        conn, photo_id=photo, group_id=group, vector=_basis(0), box=(0.0, 0.0, 0.5, 0.5)
    )
    client = _FaceClient([_detected((0.0, 0.0, 0.5, 0.25), 0)])

    _rescan(conn, originals, client, photo)

    rows = _faces(conn, photo)
    assert [(row["id"], row["group_id"]) for row in rows] == [(kept, group)]
    assert rows[0]["box_h"] == pytest.approx(0.25)


def test_an_old_face_is_kept_by_one_new_face_at_most(conn, originals):
    photo = _photo_with_original(conn, originals, "d5" * 32)
    group = add_face_group(conn)
    kept = add_face(
        conn, photo_id=photo, group_id=group, vector=_basis(0), box=(0.2, 0.2, 0.2, 0.2)
    )
    client = _FaceClient([_detected((0.2, 0.2, 0.2, 0.2), 0), _detected((0.21, 0.2, 0.2, 0.2), 3)])

    _rescan(conn, originals, client, photo)

    rows = _faces(conn, photo)
    assert len(rows) == 2
    assert [row["id"] for row in rows].count(kept) == 1
    assert all(row["group_id"] is not None for row in rows)
