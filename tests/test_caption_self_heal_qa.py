"""TECH-79: a caption skipped for a missing thumbnail heals on its own (design §8,
docs/ingest-pipeline.md *Self-healing backfills*), so the tribute picker counts the photo."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from albums.tribute import tribute_candidates
from inference.models_client import ModelsClient
from ingest.caption import backfill_captions, caption_handler
from ingest.thumbs import thumb_key
from ingest.worker import drain
from modelsvc.app import create_models_app
from search.people import PersonPhotos
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.fixtures import make_jpeg

OWNER = 1
GRID_PX = 320
DETAIL_PX = 1600
NOW = "2026-12-03T11:07:20+00:00"
STUCK_ID = 1
OTHER_ID = 2
ANNA = "Anna"
CAPTION = {
    "caption": "a woman laughing in a garden",
    "title": "Garden laugh",
    "description": "She laughs among the roses.",
    "model": "fake-vlm",
}
PIPELINE_DOC = Path(__file__).resolve().parent.parent / "docs" / "ingest-pipeline.md"


class FakeCaptionBackend:
    """The `models` service backend as the caption stage reaches it: only `caption`."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[bytes] = []

    def caption(self, image: bytes) -> dict:
        self.calls.append(image)
        if self.error is not None:
            raise self.error
        return CAPTION


def _models_client(backend: FakeCaptionBackend) -> ModelsClient:
    transport = TestClient(create_models_app(backend))._transport
    return ModelsClient("http://modelsvc", transport=transport)


def _hash(photo_id: int) -> str:
    return f"{photo_id:02x}" * 32


def _photo(conn, photo_id: int, *, thumbnailed: bool = True, caption: str | None = None) -> None:
    add_photo(
        conn,
        photo_id=photo_id,
        content_hash=_hash(photo_id),
        caption=caption,
        thumb_key=thumb_key(_hash(photo_id), GRID_PX) if thumbnailed else None,
    )


def _job(conn, photo_id: int, status: str, attempts: int = 0) -> None:
    conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, attempts, updated_at)"
        " VALUES (?, 'caption', ?, ?, ?)",
        (photo_id, status, attempts, NOW),
    )


def _caption_jobs(conn) -> dict[int, tuple[str, int]]:
    return {
        int(row["photo_id"]): (row["status"], int(row["attempts"]))
        for row in conn.execute(
            "SELECT photo_id, status, attempts FROM jobs WHERE stage = 'caption'"
        )
    }


def _stuck(conn, photo_id: int = STUCK_ID) -> None:
    """The TECH-79 state: a thumbnail now, no caption, and a caption job the no-thumbnail
    skip finished as `done`."""
    _photo(conn, photo_id)
    _job(conn, photo_id, "done")


def _drain_captions(conn, derived: LocalStorage, backend: FakeCaptionBackend) -> None:
    drain(conn, {"caption": caption_handler(derived, _models_client(backend), DETAIL_PX)})


def _caption_of(conn, photo_id: int) -> str | None:
    return conn.execute("SELECT caption FROM photos WHERE id = ?", (photo_id,)).fetchone()[
        "caption"
    ]


# --- AC1: the self-healing step queues a skipped caption again -----------------------


def test_a_done_caption_job_of_a_thumbnailed_uncaptioned_photo_is_queued_again(conn):
    _stuck(conn)

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (1, {STUCK_ID: ("pending", 0)})


def test_the_step_counts_new_and_requeued_captions_together(conn):
    _stuck(conn)
    _photo(conn, OTHER_ID)  # thumbnailed, uncaptioned, no caption job at all

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (
        2,
        {STUCK_ID: ("pending", 0), OTHER_ID: ("pending", 0)},
    )


def test_a_requeued_caption_starts_with_no_attempts(conn):
    _photo(conn, STUCK_ID)
    _job(conn, STUCK_ID, "done", attempts=2)  # two failed tries, then the skip finished it

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (1, {STUCK_ID: ("pending", 0)})


def test_a_second_step_does_not_count_the_already_requeued_caption(conn):
    _stuck(conn)

    first, second = backfill_captions(conn), backfill_captions(conn)

    assert (first, second, _caption_jobs(conn)) == (1, 0, {STUCK_ID: ("pending", 0)})


# --- AC3: the step leaves every other caption job alone ------------------------------


@pytest.mark.parametrize(
    ("thumbnailed", "caption", "status", "attempts"),
    [
        pytest.param(True, "a dog on a beach", "done", 0, id="captioned-done"),
        pytest.param(True, None, "failed", 3, id="uncaptioned-failed"),
        pytest.param(True, None, "running", 0, id="uncaptioned-running"),
        pytest.param(True, None, "pending", 2, id="uncaptioned-pending-keeps-attempts"),
        pytest.param(False, None, "done", 0, id="no-thumbnail-done"),
    ],
)
def test_the_step_requeues_only_the_skipped_caption(conn, thumbnailed, caption, status, attempts):
    _stuck(conn)  # the control: the one photo the step must queue again
    _photo(conn, OTHER_ID, thumbnailed=thumbnailed, caption=caption)
    _job(conn, OTHER_ID, status, attempts)

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (
        1,
        {STUCK_ID: ("pending", 0), OTHER_ID: (status, attempts)},
    )


def test_a_healed_photo_whose_caption_keeps_failing_ends_failed_and_stays_failed(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    make_jpeg(derived.local_path(thumb_key(_hash(STUCK_ID), DETAIL_PX)))
    _stuck(conn)
    backend = FakeCaptionBackend(error=ValueError("the VLM returned no JSON"))

    for _ in range(3):
        backfill_captions(conn)
        _drain_captions(conn, derived, backend)
    queued_after_failure = backfill_captions(conn)

    assert (len(backend.calls), _caption_jobs(conn), queued_after_failure) == (
        3,
        {STUCK_ID: ("failed", 3)},
        0,
    )


# --- AC2: the healed photo gets its caption and counts in the tribute picker ---------


def test_a_healed_photo_is_captioned_and_counted_in_the_tribute_picker(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    person = add_person(conn, name=ANNA)
    group = add_face_group(conn, person_id=person)
    for photo_id in (1, 2):
        _photo(conn, photo_id, caption=f"Anna at the party, picture {photo_id}")
        _job(conn, photo_id, "done")
    stuck_id = 3
    make_jpeg(derived.local_path(thumb_key(_hash(stuck_id), DETAIL_PX)))
    _stuck(conn, stuck_id)
    for photo_id in (1, 2, stuck_id):
        add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))
    backend = FakeCaptionBackend()

    backfill_captions(conn)
    _drain_captions(conn, derived, backend)

    assert _caption_of(conn, stuck_id) == CAPTION["caption"]
    assert tribute_candidates(conn, OWNER) == [PersonPhotos(id=person, name=ANNA, photos=3)]


# --- AC4: the skip is kept, and the skipped photo heals once its thumbnail exists ----


def test_a_caption_skipped_for_a_missing_thumbnail_heals_once_the_thumbnail_exists(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    _photo(conn, STUCK_ID, thumbnailed=False)
    _job(conn, STUCK_ID, "pending")
    backend = FakeCaptionBackend()

    _drain_captions(conn, derived, backend)
    skipped = (len(backend.calls), _caption_jobs(conn), _caption_of(conn, STUCK_ID))
    make_jpeg(derived.local_path(thumb_key(_hash(STUCK_ID), DETAIL_PX)))
    conn.execute(
        "UPDATE photos SET thumb_key = ? WHERE id = ?",
        (thumb_key(_hash(STUCK_ID), GRID_PX), STUCK_ID),
    )
    backfill_captions(conn)
    _drain_captions(conn, derived, backend)

    assert skipped == (0, {STUCK_ID: ("done", 0)}, None)
    assert (len(backend.calls), _caption_of(conn, STUCK_ID)) == (1, CAPTION["caption"])


# --- AC5: the ingest-pipeline doc states the rule ------------------------------------


def test_the_pipeline_doc_says_a_caption_skipped_for_a_missing_thumbnail_is_queued_again():
    text = PIPELINE_DOC.read_text(encoding="utf-8")
    start = text.index("**Self-healing backfills**")
    paragraph = re.sub(r"\s+", " ", text[start : text.index("\n\n", start)]).casefold()
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)

    assert any(
        all(word in sentence for word in ("caption", "skip", "thumbnail")) for sentence in sentences
    )
