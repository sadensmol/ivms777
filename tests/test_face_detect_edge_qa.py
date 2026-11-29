"""TECH-42: the face model detects at 1280 px (design §4.1, §8, §8.1).

A group-photo face is about 30-35 px once a photo is shrunk to 640 px, so the 32 px
minimum dropped it. At 1280 px the same face has twice the pixels and is kept.

Fakes only: no torch, no onnx, no model load. The fake detector answers in the format of
SCRFD-10G (nine outputs: scores, box distances and landmarks of strides 8, 16 and 32, two
anchors per cell). It reports the coloured squares it really sees in its input square, so
a face's size in px follows the size the photo was sent at.
"""

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from embedding.face_model import FaceModel
from inference.models_client import DetectedFace
from ingest.faces import FaceStageParams, faces_handler
from ingest.jobs import enqueue
from ingest.worker import drain
from models.catalog import face_model_for
from storage.local import LocalStorage
from tests.factories import add_photo

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("mac", "jetson", "cloud")
DETECT_EDGE = 1280
REVISION = "d09715916a0778919a770c343533641e250b8699"
MODEL = f"buffalo-l@{REVISION}"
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
DOCS = ("docs/design.md", "docs/models.md", "docs/ingest-pipeline.md")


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
                             vector=tuple(face["vector"]), model=MODEL)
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


@pytest.fixture
def originals(tmp_path):
    return LocalStorage(tmp_path / "orig")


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


def test_the_face_model_declares_a_detection_edge_of_1280_on_every_profile():
    edges = {}
    for profile in PROFILES:
        entry = face_model_for(profile)
        edges[profile] = entry.input_edge if entry is not None else None

    assert edges == dict.fromkeys(PROFILES, DETECT_EDGE)


def test_the_faces_step_sends_a_1680x1154_photo_as_1280x879(conn, originals):
    client = _SizeClient()

    _run_faces_step(conn, originals, client, _picture(GROUP_PHOTO, []))

    assert _sent_size(client) == GROUP_PHOTO_SENT


def test_the_faces_step_sends_a_photo_under_1280_px_at_its_own_size(conn, originals):
    client = _SizeClient()

    _run_faces_step(conn, originals, client, _picture(SMALL_PHOTO, []))

    assert _sent_size(client) == SMALL_PHOTO


def test_the_detector_reads_a_1280_px_square_and_keeps_only_faces_of_32_px_or_more():
    child, detector = _child()
    picture = _picture(GROUP_PHOTO_SENT, [((200, 300), 53, RED), ((800, 400), 30, GREEN)])

    faces = child.detect(picture)["faces"]

    assert detector.inputs == [(1, 3, DETECT_EDGE, DETECT_EDGE)]
    assert len(faces) == 1
    assert faces[0]["box"] == pytest.approx([200 / 1280, 300 / 879, 53 / 1280, 53 / 879],
                                            abs=0.003)


def test_a_70_px_group_photo_face_is_stored_and_a_34_px_face_is_dropped(conn, originals):
    child, _ = _child()
    original = _picture(GROUP_PHOTO, [((400, 500), 70, RED), ((1200, 300), 34, GREEN)])

    photo_id = _run_faces_step(conn, originals, _FaceModelClient(child), original)

    rows = conn.execute("SELECT box_x, box_y, box_w, box_h FROM faces WHERE photo_id = ?",
                        (photo_id,)).fetchall()
    assert len(rows) == 1
    assert list(rows[0]) == pytest.approx([400 / 1680, 500 / 1154, 70 / 1680, 70 / 1154],
                                          abs=0.004)


def test_the_docs_state_an_input_edge_of_1280():
    stated = {doc: bool(re.search(r"`input_edge`\s*\(?1280\b",
                                  (REPO_ROOT / doc).read_text(encoding="utf-8")))
              for doc in DOCS}

    assert stated == dict.fromkeys(DOCS, True)


def test_no_doc_of_the_face_model_still_says_640_px():
    mentions = {doc: re.findall(r"[^\n]{0,40}\b640\b[^\n]{0,20}",
                                (REPO_ROOT / doc).read_text(encoding="utf-8"))
                for doc in DOCS}

    assert mentions == {doc: [] for doc in DOCS}
