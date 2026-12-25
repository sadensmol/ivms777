"""The `faces` stage (design §8): every photo gets a job, the worker stores the faces the
models service finds, a re-run replaces them, an outage defers the job, and a face that
joins a named group is that person at once. A fake models client; no model."""

import dataclasses
import io
import struct
from collections.abc import Callable

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from embedding.face_model import FaceModel
from inference.models_client import DetectedFace
from ingest.faces import FaceStageParams, backfill_faces, face_scan, faces_handler
from ingest.jobs import enqueue, reprocess_one
from ingest.people import people_in_photos
from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab
from ingest.worker import Preempted, drain
from models.catalog import ModelEntry, face_model_for
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from web.app import VOCAB_PATH
from web.deps import build_context

MODEL = "buffalo-l@d09715916a0778919a770c343533641e250b8699"
PARAMS = FaceStageParams(match_threshold=0.5, input_edge=640)
ORIENTATION = 0x0112


def _basis(index: int) -> tuple[float, ...]:
    return tuple(1.0 if i == index else 0.0 for i in range(512))


def _detected(box, index: int, score: float = 0.9) -> DetectedFace:
    return DetectedFace(box=box, score=score, vector=_basis(index), model=MODEL)


class _FaceClient:
    """`ModelsClient.detect_faces` alone: answers its replies in order, or raises."""

    def __init__(self, *replies: list[DetectedFace], error: Exception | None = None) -> None:
        self.replies = list(replies)
        self.error = error
        self.images: list[bytes] = []

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        self.images.append(image)
        if self.error is not None:
            raise self.error
        return self.replies.pop(0)


def _jpeg(size=(800, 600), orientation: int | None = None) -> bytes:
    image = Image.new("RGB", size, "gray")
    exif = image.getexif()
    if orientation is not None:
        exif[ORIENTATION] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


@pytest.fixture
def originals(tmp_path):
    return LocalStorage(tmp_path / "orig")


def _photo(conn, originals, content_hash="aa" * 32, data=None) -> int:
    photo_id = add_photo(conn, content_hash=content_hash)
    key = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]
    originals.write(key, data or _jpeg())
    return photo_id


def _run(conn, originals, client, photo_id) -> None:
    enqueue(conn, photo_id, "faces")
    drain(conn, {"faces": faces_handler(originals, client, PARAMS)}, ("faces",))


def _faces(conn, photo_id):
    return conn.execute(
        "SELECT box_x, box_y, box_w, box_h, score, vector, model, group_id FROM faces"
        " WHERE photo_id = ? ORDER BY box_x", (photo_id,)).fetchall()


def _job(conn, photo_id):
    return conn.execute("SELECT status, error FROM jobs WHERE photo_id = ? AND stage = 'faces'",
                        (photo_id,)).fetchone()


def test_backfill_queues_a_faces_job_for_every_photo_without_one(conn):
    first = add_photo(conn, content_hash="a1")
    second = add_photo(conn, content_hash="a2")
    enqueue(conn, first, "faces")
    conn.execute("UPDATE jobs SET status = 'done' WHERE photo_id = ?", (first,))

    assert backfill_faces(conn, None) == 1
    assert _job(conn, first)["status"] == "done"
    second_job = _job(conn, second)
    assert second_job is not None and second_job["status"] == "pending"


def test_the_stage_stores_each_face_with_its_box_score_vector_and_model(conn, originals):
    photo = _photo(conn, originals)
    client = _FaceClient([_detected((0.1, 0.2, 0.3, 0.4), 0, 0.91),
                          _detected((0.6, 0.1, 0.2, 0.2), 1, 0.82)])

    _run(conn, originals, client, photo)

    rows = _faces(conn, photo)
    assert [v for r in rows for v in (r["box_x"], r["box_y"], r["box_w"], r["box_h"])] == (
        pytest.approx([0.1, 0.2, 0.3, 0.4, 0.6, 0.1, 0.2, 0.2]))
    assert [r["score"] for r in rows] == pytest.approx([0.91, 0.82])
    assert [struct.unpack("<512f", r["vector"]) for r in rows] == [_basis(0), _basis(1)]
    assert {r["model"] for r in rows} == {MODEL}
    assert all(r["group_id"] is not None for r in rows)
    assert _job(conn, photo)["status"] == "done"


def test_a_rerun_replaces_the_faces_of_the_photo(conn, originals):
    photo = _photo(conn, originals)
    client = _FaceClient([_detected((0.1, 0.1, 0.2, 0.2), 0), _detected((0.5, 0.1, 0.2, 0.2), 1)],
                         [_detected((0.7, 0.3, 0.1, 0.1), 2)])
    _run(conn, originals, client, photo)

    reprocess_one(conn, photo, "faces")
    drain(conn, {"faces": faces_handler(originals, client, PARAMS)}, ("faces",))

    rows = _faces(conn, photo)
    assert len(client.images) == 2
    assert [v for r in rows for v in (r["box_x"], r["box_y"])] == pytest.approx([0.7, 0.3])


def test_the_photo_is_sent_upright_and_shrunk_to_the_input_edge(conn, originals):
    # EXIF orientation 6: stored 1280x960, shown rotated a quarter turn as 960x1280.
    photo = _photo(conn, originals, data=_jpeg((1280, 960), orientation=6))
    client = _FaceClient([])

    _run(conn, originals, client, photo)

    assert len(client.images) == 1
    assert Image.open(io.BytesIO(client.images[0])).size == (480, 640)


def test_a_photo_smaller_than_the_input_edge_is_sent_at_its_own_size(conn, originals):
    photo = _photo(conn, originals, data=_jpeg((320, 240)))
    client = _FaceClient([])

    _run(conn, originals, client, photo)

    assert len(client.images) == 1
    assert Image.open(io.BytesIO(client.images[0])).size == (320, 240)


def test_a_models_service_outage_leaves_the_job_pending_with_no_faces(conn, originals):
    photo = _photo(conn, originals)
    client = _FaceClient(error=httpx.ConnectError("connection refused"))

    try:
        _run(conn, originals, client, photo)
    except Preempted:
        stage_stopped = True
    else:
        stage_stopped = False

    job = _job(conn, photo)
    assert len(client.images) == 1
    assert (job["status"], bool(job["error"])) == ("pending", True)
    assert _faces(conn, photo) == []
    assert stage_stopped


def test_a_drain_pass_with_the_models_service_down_defers_the_faces_job(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_context(settings)
    photo = _photo(ctx.conn, ctx.originals, content_hash="cd" * 32)
    enqueue(ctx.conn, photo, "thumbnail")

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    job = _job(ctx.conn, photo)
    assert job is not None and job["status"] == "pending"
    assert _faces(ctx.conn, photo) == []


def test_a_new_face_that_matches_a_named_group_is_that_person_at_once(conn, originals):
    known = add_photo(conn, content_hash="k1")
    ann = add_person(conn, name="Ann")
    group = add_face_group(conn, person_id=ann)
    add_face(conn, photo_id=known, group_id=group, vector=_basis(0))
    add_face(conn, photo_id=known, group_id=group, vector=_basis(0))
    photo = _photo(conn, originals)
    client = _FaceClient([_detected((0.2, 0.2, 0.3, 0.3), 0)])

    _run(conn, originals, client, photo)

    assert [r["group_id"] for r in _faces(conn, photo)] == [group]
    assert people_in_photos(conn, 1, [photo]) == {photo: ["Ann"]}


PROFILES = ("mac", "jetson", "cloud")
DETECT_EDGE = 1280
REVISION = "d09715916a0778919a770c343533641e250b8699"
DETECTION_MODEL = f"buffalo-l@{REVISION}"
MATCH_THRESHOLD = 0.5
STRIDES = (8, 16, 32)
ANCHORS = 2
STRIDE = 8
SCORE = 0.9
DETECT_MEAN, DETECT_STD = 127.5, 128.0
COLOR_TOLERANCE = 96
RED = (255, 0, 0)
GREEN = (0, 255, 0)
RAW_VECTOR = [3.0, 4.0] + [0.0] * 510
# Five landmarks inside a face, as fractions of its side from its centre.
LANDMARKS = ((-0.2, -0.15), (0.2, -0.15), (0.0, 0.05), (-0.15, 0.25), (0.15, 0.25))
GROUP_PHOTO = (1680, 1154)
GROUP_PHOTO_SENT = (1280, 879)
SMALL_PHOTO = (1024, 768)


class _Tensor(np.ndarray):
    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _tensor(array) -> _Tensor:
    return np.asarray(array).view(_Tensor)


class _SquareDetector:
    """SCRFD outputs for the red and green squares in its input: each square is one face
    with a score of 0.9, boxed as seen, on the stride-8 anchor at its centre."""

    def __init__(self) -> None:
        self.inputs: list[tuple[int, ...]] = []

    def __call__(self, x):
        blob = np.asarray(x)
        self.inputs.append(blob.shape)
        pixels = blob[0].transpose(1, 2, 0) * DETECT_STD + DETECT_MEAN
        edge = pixels.shape[0]
        outputs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for stride in STRIDES:
            count = (edge // stride) ** 2 * ANCHORS
            outputs[stride] = (np.zeros((count, 1), np.float32),
                               np.zeros((count, 4), np.float32),
                               np.zeros((count, 10), np.float32))
        cells = edge // STRIDE
        score, box, kps = outputs[STRIDE]
        for color in (RED, GREEN):
            ys, xs = np.nonzero(np.abs(pixels - np.asarray(color)).max(axis=2) < COLOR_TOLERANCE)
            if not len(xs):
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            cell_x, cell_y = int(center_x) // STRIDE, int(center_y) // STRIDE
            anchor_x, anchor_y = cell_x * STRIDE, cell_y * STRIDE
            index = (cell_y * cells + cell_x) * ANCHORS
            side = min(x2 - x1, y2 - y1)
            score[index, 0] = SCORE
            box[index] = [(anchor_x - x1) / STRIDE, (anchor_y - y1) / STRIDE,
                          (x2 - anchor_x) / STRIDE, (y2 - anchor_y) / STRIDE]
            kps[index] = [v for fx, fy in LANDMARKS
                          for v in ((center_x + fx * side - anchor_x) / STRIDE,
                                    (center_y + fy * side - anchor_y) / STRIDE)]
        return [_tensor(outputs[s][part]) for part in range(3) for s in STRIDES]


class _Recognizer:
    def __call__(self, batch):
        count = np.asarray(batch).shape[0]
        return _tensor(np.tile(np.asarray(RAW_VECTOR, np.float32), (count, 1)))


class _SizeClient:
    """`ModelsClient.detect_faces` alone: keeps each image it is sent, finds no face."""

    def __init__(self) -> None:
        self.images: list[bytes] = []

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        self.images.append(image)
        return []


class _FaceModelClient:
    """`ModelsClient.detect_faces` answered by a face child with the fake detector, as
    `POST /faces/detect` answers it."""

    def __init__(self, child: FaceModel) -> None:
        self.child = child

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        result = self.child.detect(image)
        return [DetectedFace(box=tuple(face["box"]), score=face["score"],
                             vector=tuple(face["vector"]), model=DETECTION_MODEL)
                for face in result["faces"]]


def _picture(size: tuple[int, int], squares: list[tuple[tuple[int, int], int, tuple]]) -> bytes:
    image = Image.new("RGB", size, "black")
    draw = ImageDraw.Draw(image)
    for (left, top), side, color in squares:
        draw.rectangle((left, top, left + side - 1, top + side - 1), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _child() -> tuple[FaceModel, _SquareDetector]:
    detector = _SquareDetector()
    return FaceModel.loaded(detector, _Recognizer(), REVISION, tensor=_tensor), detector


def _catalog_params() -> FaceStageParams:
    entry = face_model_for("jetson")
    assert entry is not None and entry.input_edge is not None
    return FaceStageParams(match_threshold=MATCH_THRESHOLD, input_edge=entry.input_edge)


def _run_faces_step(conn, originals, client, original: bytes) -> int:
    photo_id = add_photo(conn, content_hash="ab" * 32)
    key = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]
    originals.write(key, original)
    enqueue(conn, photo_id, "faces")
    drain(conn, {"faces": faces_handler(originals, client, _catalog_params())}, ("faces",))
    return photo_id


def _sent_size(client: _SizeClient) -> tuple[int, int]:
    assert len(client.images) == 1
    with Image.open(io.BytesIO(client.images[0])) as image:
        return image.size


class TestFaceDetectionSize:
    """: the face model detects at 1280 px (design §4.1, §8, §8.1)."""

    @pytest.fixture
    def originals(self, tmp_path):
        return LocalStorage(tmp_path / "orig")

    def test_the_face_model_declares_a_detection_edge_of_1280_on_every_profile(self):
        edges = {}
        for profile in PROFILES:
            entry = face_model_for(profile)
            edges[profile] = entry.input_edge if entry is not None else None

        assert edges == dict.fromkeys(PROFILES, DETECT_EDGE)

    def test_the_faces_step_sends_a_1680x1154_photo_as_1280x879(self, conn, originals):
        client = _SizeClient()

        _run_faces_step(conn, originals, client, _picture(GROUP_PHOTO, []))

        assert _sent_size(client) == GROUP_PHOTO_SENT

    def test_the_faces_step_sends_a_photo_under_1280_px_at_its_own_size(self, conn, originals):
        client = _SizeClient()

        _run_faces_step(conn, originals, client, _picture(SMALL_PHOTO, []))

        assert _sent_size(client) == SMALL_PHOTO

    def test_the_detector_reads_a_1280_px_square_and_keeps_only_faces_of_32_px_or_more(self):
        child, detector = _child()
        picture = _picture(GROUP_PHOTO_SENT, [((200, 300), 53, RED), ((800, 400), 30, GREEN)])

        faces = child.detect(picture)["faces"]

        assert detector.inputs == [(1, 3, DETECT_EDGE, DETECT_EDGE)]
        assert len(faces) == 1
        assert faces[0]["box"] == pytest.approx([200 / 1280, 300 / 879, 53 / 1280, 53 / 879],
                                                abs=0.003)

    def test_a_70_px_group_photo_face_is_stored_and_a_34_px_face_is_dropped(self, conn, originals):
        child, _ = _child()
        original = _picture(GROUP_PHOTO, [((400, 500), 70, RED), ((1200, 300), 34, GREEN)])

        photo_id = _run_faces_step(conn, originals, _FaceModelClient(child), original)

        rows = conn.execute("SELECT box_x, box_y, box_w, box_h FROM faces WHERE photo_id = ?",
                            (photo_id,)).fetchall()
        assert len(rows) == 1
        assert list(rows[0]) == pytest.approx([400 / 1680, 500 / 1154, 70 / 1680, 70 / 1154],
                                              abs=0.004)



OLD_SCAN = "buffalo-l@old/640/0.7/32"
CURRENT_SCAN = "buffalo-l@new/1280/0.7/32"
RESCAN_PARAMS = FaceStageParams(match_threshold=0.5, input_edge=1280)
NEW_SCORE = 0.77
OWNER = 1


def _rescan_detected(box: tuple[float, float, float, float], index: int) -> DetectedFace:
    return DetectedFace(box=box, score=NEW_SCORE, vector=_basis(index), model=MODEL)


class _RescanFaceClient:
    """`ModelsClient.detect_faces` alone: answers one reply per call, in order."""

    def __init__(self, *replies: list[DetectedFace]) -> None:
        self.replies = list(replies)

    def detect_faces(self, image: bytes, *, timeout: float = 600.0) -> list[DetectedFace]:
        return self.replies.pop(0)


def _rescan_jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), "gray").save(buffer, format="JPEG")
    return buffer.getvalue()


def _photo_with_original(conn, originals, content_hash: str) -> int:
    photo_id = add_photo(conn, content_hash=content_hash)
    key = conn.execute("SELECT storage_key FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]
    originals.write(key, _rescan_jpeg())
    return photo_id


def _scanned_photo(conn, content_hash: str, scan: str | None, status: str = "done") -> int:
    photo_id = add_photo(conn, content_hash=content_hash, faces_scan=scan)
    enqueue(conn, photo_id, "faces")
    conn.execute(
        "UPDATE jobs SET status = ?, attempts = ? WHERE photo_id = ? AND stage = 'faces'",
        (status, 3 if status == "failed" else 1, photo_id),
    )
    return photo_id


def _rescan_job(conn, photo_id):
    return conn.execute(
        "SELECT status, attempts FROM jobs WHERE photo_id = ? AND stage = 'faces'", (photo_id,)
    ).fetchone()


def _stamp(conn, photo_id) -> str | None:
    return conn.execute("SELECT faces_scan FROM photos WHERE id = ?", (photo_id,)).fetchone()[0]


def _rescan(conn, originals, client, photo_id) -> None:
    reprocess_one(conn, photo_id, "faces")
    drain(conn, {"faces": faces_handler(originals, client, RESCAN_PARAMS)}, ("faces",))


def _rescan_faces(conn, photo_id):
    return conn.execute(
        "SELECT id, box_x, box_y, box_w, box_h, score, model, group_id, pinned FROM faces"
        " WHERE photo_id = ? ORDER BY id",
        (photo_id,),
    ).fetchall()


def _with_revision(entry: ModelEntry, revision: str) -> ModelEntry:
    return dataclasses.replace(entry, source=dataclasses.replace(entry.source, revision=revision))


class TestFacesRescan:
    """: a photo is scanned for faces again when the declared detection settings change (design §4.1, §8), and a new scan keeps each face it finds again with its group, its name and its 'Not this person' pin (§6)."""

    @pytest.fixture
    def originals(self, tmp_path):
        return LocalStorage(tmp_path / "orig")

    def test_a_photo_scanned_before_the_stamp_existed_is_queued_again(self, conn):
        photo = _scanned_photo(conn, "b1", None)

        queued = backfill_faces(conn, CURRENT_SCAN)

        job = _rescan_job(conn, photo)
        assert queued == 1
        assert (job["status"], job["attempts"]) == ("pending", 0)
        assert _stamp(conn, photo) == CURRENT_SCAN

    def test_a_photo_scanned_with_old_settings_is_queued_again_once(self, conn):
        stale = _scanned_photo(conn, "b2", OLD_SCAN)
        current = _scanned_photo(conn, "b3", CURRENT_SCAN)

        first = backfill_faces(conn, CURRENT_SCAN)
        conn.execute("UPDATE jobs SET status = 'done' WHERE photo_id = ? AND stage = 'faces'", (stale,))
        second = backfill_faces(conn, CURRENT_SCAN)

        assert (first, second) == (1, 0)
        assert _rescan_job(conn, stale)["status"] == "done"
        assert _rescan_job(conn, current)["status"] == "done"
        assert _stamp(conn, stale) == CURRENT_SCAN
        assert _stamp(conn, current) == CURRENT_SCAN

    def test_a_failed_job_with_old_settings_starts_its_attempts_again(self, conn):
        photo = _scanned_photo(conn, "b4", OLD_SCAN, status="failed")

        backfill_faces(conn, CURRENT_SCAN)

        job = _rescan_job(conn, photo)
        assert (job["status"], job["attempts"]) == ("pending", 0)
        assert _stamp(conn, photo) == CURRENT_SCAN

    def test_a_new_photo_gets_the_stamp_when_its_first_job_is_queued(self, conn):
        photo = add_photo(conn, content_hash="b5")

        assert backfill_faces(conn, CURRENT_SCAN) == 1

        assert _rescan_job(conn, photo)["status"] == "pending"
        assert _stamp(conn, photo) == CURRENT_SCAN

    def test_a_worker_pass_queues_again_a_photo_scanned_before_the_stamp(self, settings):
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
        assert _rescan_job(ctx.conn, photo)["status"] == "pending"
        assert stamp is not None and stamp != ""

    def test_the_stamp_names_the_model_its_revision_and_the_detection_settings(self):
        entry = face_model_for("mac")
        assert entry is not None

        stamp = face_scan(entry)

        for part in ("buffalo-l", "d09715916a0778919a770c343533641e250b8699", "1280", "0.7", "32"):
            assert part in stamp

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
        self,
        change: Callable[[ModelEntry], ModelEntry],
    ) -> None:
        entry = face_model_for("mac")
        assert entry is not None

        assert face_scan(change(entry)) != face_scan(entry)

    def test_a_rescan_keeps_a_face_found_again_with_its_group_name_and_pin(self, conn, originals):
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
        client = _RescanFaceClient(
            [_rescan_detected((0.11, 0.1, 0.2, 0.2), 0), _rescan_detected((0.4, 0.75, 0.05, 0.05), 2)]
        )

        _rescan(conn, originals, client, photo)

        rows = {row["id"]: row for row in _rescan_faces(conn, photo)}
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

    def test_an_unpinned_face_found_again_keeps_its_group_when_its_vector_moves(self, conn, originals):
        photo = _photo_with_original(conn, originals, "d2" * 32)
        ann = add_person(conn, name="Ann")
        ann_group = add_face_group(conn, person_id=ann)
        kept = add_face(
            conn, photo_id=photo, group_id=ann_group, vector=_basis(0), box=(0.2, 0.2, 0.3, 0.3)
        )
        elsewhere = add_photo(conn, content_hash="d3")
        bob_group = add_face_group(conn, person_id=add_person(conn, name="Bob"))
        add_face(conn, photo_id=elsewhere, group_id=bob_group, vector=_basis(5))
        client = _RescanFaceClient([_rescan_detected((0.21, 0.2, 0.3, 0.3), 5)])

        _rescan(conn, originals, client, photo)

        rows = _rescan_faces(conn, photo)
        assert [(row["id"], row["group_id"]) for row in rows] == [(kept, ann_group)]

    def test_a_face_at_exactly_half_overlap_is_found_again(self, conn, originals):
        photo = _photo_with_original(conn, originals, "d4" * 32)
        group = add_face_group(conn)
        kept = add_face(
            conn, photo_id=photo, group_id=group, vector=_basis(0), box=(0.0, 0.0, 0.5, 0.5)
        )
        client = _RescanFaceClient([_rescan_detected((0.0, 0.0, 0.5, 0.25), 0)])

        _rescan(conn, originals, client, photo)

        rows = _rescan_faces(conn, photo)
        assert [(row["id"], row["group_id"]) for row in rows] == [(kept, group)]
        assert rows[0]["box_h"] == pytest.approx(0.25)

    def test_an_old_face_is_kept_by_one_new_face_at_most(self, conn, originals):
        photo = _photo_with_original(conn, originals, "d5" * 32)
        group = add_face_group(conn)
        kept = add_face(
            conn, photo_id=photo, group_id=group, vector=_basis(0), box=(0.2, 0.2, 0.2, 0.2)
        )
        client = _RescanFaceClient([_rescan_detected((0.2, 0.2, 0.2, 0.2), 0), _rescan_detected((0.21, 0.2, 0.2, 0.2), 3)])

        _rescan(conn, originals, client, photo)

        rows = _rescan_faces(conn, photo)
        assert len(rows) == 2
        assert [row["id"] for row in rows].count(kept) == 1
        assert all(row["group_id"] is not None for row in rows)
