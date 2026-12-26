from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from albums.tribute import tribute_candidates
from embedding.fakes import FakeEmbedder
from inference.models_client import ModelsClient
from ingest.caption import backfill_captions, caption_handler
from ingest.jobs import enqueue, reprocess_one, stage_counts
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab, seed_tags
from ingest.worker import drain
from modelsvc.app import create_models_app
from search.keyword import keyword_search
from search.people import PersonPhotos
from search.retriever import Query, candidates
from storage.local import LocalStorage
from tests.factories import add_face, add_face_group, add_person, add_photo, receive_clip
from tests.fixtures import make_clip, make_jpeg, process_library

VOCAB = load_vocab(Path("vocab.yaml"))


class FakeCaptionBackend:
    """Minimal `ModelBackend` double (design §5.1): the caption stage is now a
    thin HTTP client of the `models` service, so it is proven here the same
    way as tests/test_models_client.py — round-tripped over a real
    `create_models_app`, no local captioner. Only `caption` is exercised."""

    def __init__(self, response: dict | None = None, *, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[bytes] = []

    def caption(self, image: bytes) -> dict:
        self.calls.append(image)
        if self.error is not None:
            raise self.error
        return self.response


def _models_client(backend) -> ModelsClient:
    app = create_models_app(backend)
    transport = TestClient(app)._transport
    return ModelsClient("http://modelsvc", transport=transport)


def _photo_with_detail_thumb(conn, derived, pid, hash_hex, detail_px=1600):
    make_jpeg(derived.local_path(thumb_key(hash_hex, detail_px)))  # the image the VLM reads
    add_photo(conn, photo_id=pid, content_hash=hash_hex, thumb_key=thumb_key(hash_hex, 320))


def test_caption_stage_writes_caption_title_description_and_no_tags(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    seed_tags(conn, VOCAB)
    _photo_with_detail_thumb(conn, derived, 1, "aa" * 32)
    backend = FakeCaptionBackend({
        "caption": "a dog on a beach",
        "title": "Beach day",
        "description": "A dog runs on the sand.",
        "model": "fake-vlm",
    })
    models_client = _models_client(backend)
    enqueue(conn, 1, "caption")

    drain(conn, {"caption": caption_handler(derived, models_client, 1600)})

    row = conn.execute(
        "SELECT caption, caption_model, ai_title, ai_description FROM photos WHERE id = 1"
    ).fetchone()
    assert row["caption"] == "a dog on a beach"
    assert row["ai_title"] == "Beach day"
    assert "sand" in row["ai_description"]
    assert row["caption_model"] == "fake-vlm"  # the ACTUAL model the service used
    # The caption model writes NO tags — tags are SigLIP-only (design §7).
    assert conn.execute("SELECT COUNT(*) FROM photo_tags WHERE photo_id = 1").fetchone()[0] == 0
    # The caption TEXT is still indexed into FTS, so keyword search finds it.
    assert conn.execute("SELECT rowid FROM photo_fts WHERE photo_fts MATCH 'beach'").fetchone() is not None
    # The caption stage writes TEXT only; the §9 vector is embedded separately in the
    # SigLIP group (backfill_caption_vectors), so it is NOT set by this stage.
    assert conn.execute("SELECT caption_vec FROM photos WHERE id = 1").fetchone()["caption_vec"] is None
    assert stage_counts(conn, "caption")["done"] == 1


def test_backfill_caption_vectors_embeds_only_captioned_photos(conn):
    # The §9 caption-vector embed is its OWN stage (`caption_embed`, drained in one
    # batch in pipeline group 2c): it embeds the photos whose stage is pending, via
    # the dedicated text embedder (nomic in prod, fake here), and leaves un-captioned
    # photos alone.
    from embedding.store import read_caption_vector
    from inference.fakes import FakeInferenceClient
    from ingest.caption import backfill_caption_embeds, backfill_caption_vectors

    add_photo(conn, photo_id=1, content_hash="a" * 64, thumb_key="1.jpg", caption="a dog on a beach")
    add_photo(conn, photo_id=2, content_hash="b" * 64, thumb_key="2.jpg")  # no caption

    assert backfill_caption_embeds(conn) == 1  # only the captioned one is queued
    n = backfill_caption_vectors(conn, FakeInferenceClient(), "fake")

    assert n == 1
    assert read_caption_vector(conn, 1) is not None
    assert read_caption_vector(conn, 2) is None
    assert stage_counts(conn, "caption_embed")["done"] == 1
    # Idempotent: a second pass finds nothing pending.
    assert backfill_caption_vectors(conn, FakeInferenceClient(), "fake") == 0


def test_photos_embedded_before_the_stage_existed_read_as_done(conn):
    # A library whose captions were embedded by the old caption_vec-driven backfill
    # has no job rows; without this it showed "0 done · 0 pending" next to four rows
    # reading "206 done", which reads as a broken stage, not a finished one.
    from embedding.vectors import to_blob
    from ingest.caption import backfill_caption_embeds

    add_photo(conn, photo_id=1, content_hash="a" * 64, thumb_key="1.jpg",
              caption="a dog on a beach", caption_vec=to_blob([0.1, 0.2, 0.3]))
    add_photo(conn, photo_id=2, content_hash="b" * 64, thumb_key="2.jpg", caption="a cat")

    assert backfill_caption_embeds(conn) == 1  # only the un-embedded one is work
    counts = stage_counts(conn, "caption_embed")
    assert counts["done"] == 1 and counts["pending"] == 1


def test_a_new_caption_requeues_its_vector(conn, tmp_path):
    # A re-caption must not keep the OLD text's vector: writing a caption resets the
    # photo's `caption_embed` stage, so the next drain re-embeds it.
    from embedding.store import read_caption_vector
    from inference.fakes import FakeInferenceClient
    from ingest.caption import backfill_caption_vectors

    derived = LocalStorage(tmp_path / "thumbs")
    _photo_with_detail_thumb(conn, derived, 1, "aa" * 32)
    backend = FakeCaptionBackend({
        "caption": "a dog on a beach", "title": "Beach day",
        "description": "A dog runs on the sand.", "model": "fake-vlm",
    })
    enqueue(conn, 1, "caption")
    drain(conn, {"caption": caption_handler(derived, _models_client(backend), 1600)})

    assert stage_counts(conn, "caption_embed")["pending"] == 1
    backfill_caption_vectors(conn, FakeInferenceClient(), "fake")
    assert read_caption_vector(conn, 1) is not None
    assert stage_counts(conn, "caption_embed")["done"] == 1


def test_caption_makes_a_photo_findable_by_keyword(conn, tmp_path):
    from search.keyword import keyword_search

    derived = LocalStorage(tmp_path / "thumbs")
    seed_tags(conn, VOCAB)
    _photo_with_detail_thumb(conn, derived, 1, "cc" * 32)
    backend = FakeCaptionBackend({
        "caption": "a slice of Neapolitan pizza",
        "title": "Pizza night",
        "description": "A cheesy slice on a plate.",
        "model": "fake-vlm",
    })
    models_client = _models_client(backend)
    enqueue(conn, 1, "caption")
    drain(conn, {"caption": caption_handler(derived, models_client, 1600)})
    assert keyword_search(conn, owner_id=1, query="Neapolitan", k=10) == [1]


def test_caption_skips_a_photo_with_no_thumbnail(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    seed_tags(conn, VOCAB)
    add_photo(conn, photo_id=1, content_hash="dd" * 32, thumb_key=None)  # no thumbnail
    backend = FakeCaptionBackend()  # must never be called
    models_client = _models_client(backend)
    enqueue(conn, 1, "caption")

    drain(conn, {"caption": caption_handler(derived, models_client, 1600)})

    assert conn.execute("SELECT caption FROM photos WHERE id = 1").fetchone()["caption"] is None
    assert stage_counts(conn, "caption")["done"] == 1  # skipped cleanly, not a crash/failure
    assert backend.calls == []


def test_caption_falls_back_to_the_grid_thumb_when_the_detail_is_missing(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    seed_tags(conn, VOCAB)
    hash_hex = "ee" * 32
    make_jpeg(derived.local_path(thumb_key(hash_hex, 320)))  # only the grid thumb exists
    add_photo(conn, photo_id=1, content_hash=hash_hex, thumb_key=thumb_key(hash_hex, 320))
    backend = FakeCaptionBackend({
        "caption": "c", "title": "t", "description": "d", "model": "fake-vlm",
    })
    models_client = _models_client(backend)
    enqueue(conn, 1, "caption")

    drain(conn, {"caption": caption_handler(derived, models_client, 1600)})

    assert conn.execute("SELECT caption FROM photos WHERE id = 1").fetchone()["caption"] == "c"


def test_models_client_caption_error_leaves_the_photo_uncaptioned(conn, tmp_path):
    # A failed `/caption` call (the service's captioner errored) must not write a
    # half row — the job is failed, not done, and retried later.
    derived = LocalStorage(tmp_path / "thumbs")
    seed_tags(conn, VOCAB)
    _photo_with_detail_thumb(conn, derived, 1, "bb" * 32)
    backend = FakeCaptionBackend(error=ValueError("bad output from the VLM"))
    models_client = _models_client(backend)
    enqueue(conn, 1, "caption")

    drain(conn, {"caption": caption_handler(derived, models_client, 1600)})

    assert conn.execute("SELECT caption FROM photos WHERE id = 1").fetchone()["caption"] is None
    assert stage_counts(conn, "caption")["done"] == 0  # not marked done; retried later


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


class HealingCaptionBackend:
    """The `models` service backend as the caption stage reaches it: only `caption`, with
    an optional failure."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[bytes] = []

    def caption(self, image: bytes) -> dict:
        self.calls.append(image)
        if self.error is not None:
            raise self.error
        return CAPTION


def _healing_models_client(backend: HealingCaptionBackend) -> ModelsClient:
    transport = TestClient(create_models_app(backend))._transport
    return ModelsClient("http://modelsvc", transport=transport)


def _hash(photo_id: int) -> str:
    return f"{photo_id:02x}" * 32


def _heal_photo(conn, photo_id: int, *, thumbnailed: bool = True, caption: str | None = None) -> None:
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
    """A thumbnail now, no caption, and a caption job the no-thumbnail skip finished as
    `done`."""
    _heal_photo(conn, photo_id)
    _job(conn, photo_id, "done")


def _drain_captions(conn, derived: LocalStorage, backend: HealingCaptionBackend) -> None:
    drain(conn, {"caption": caption_handler(derived, _healing_models_client(backend), DETAIL_PX)})


def _caption_of(conn, photo_id: int) -> str | None:
    return conn.execute("SELECT caption FROM photos WHERE id = ?", (photo_id,)).fetchone()[
        "caption"
    ]




def test_a_done_caption_job_of_a_thumbnailed_uncaptioned_photo_is_queued_again(conn):
    _stuck(conn)

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (1, {STUCK_ID: ("pending", 0)})


def test_the_step_counts_new_and_requeued_captions_together(conn):
    _stuck(conn)
    _heal_photo(conn, OTHER_ID)  # thumbnailed, uncaptioned, no caption job at all

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (
        2,
        {STUCK_ID: ("pending", 0), OTHER_ID: ("pending", 0)},
    )


def test_a_requeued_caption_starts_with_no_attempts(conn):
    _heal_photo(conn, STUCK_ID)
    _job(conn, STUCK_ID, "done", attempts=2)  # two failed tries, then the skip finished it

    queued = backfill_captions(conn)

    assert (queued, _caption_jobs(conn)) == (1, {STUCK_ID: ("pending", 0)})


def test_a_second_step_does_not_count_the_already_requeued_caption(conn):
    _stuck(conn)

    first, second = backfill_captions(conn), backfill_captions(conn)

    assert (first, second, _caption_jobs(conn)) == (1, 0, {STUCK_ID: ("pending", 0)})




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
    _heal_photo(conn, OTHER_ID, thumbnailed=thumbnailed, caption=caption)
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
    backend = HealingCaptionBackend(error=ValueError("the VLM returned no JSON"))

    for _ in range(3):
        backfill_captions(conn)
        _drain_captions(conn, derived, backend)
    queued_after_failure = backfill_captions(conn)

    assert (len(backend.calls), _caption_jobs(conn), queued_after_failure) == (
        3,
        {STUCK_ID: ("failed", 3)},
        0,
    )




def test_a_healed_photo_is_captioned_and_counted_in_the_tribute_picker(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    person = add_person(conn, name=ANNA)
    group = add_face_group(conn, person_id=person)
    for photo_id in (1, 2):
        _heal_photo(conn, photo_id, caption=f"Anna at the party, picture {photo_id}")
        _job(conn, photo_id, "done")
    stuck_id = 3
    make_jpeg(derived.local_path(thumb_key(_hash(stuck_id), DETAIL_PX)))
    _stuck(conn, stuck_id)
    for photo_id in (1, 2, stuck_id):
        add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))
    backend = HealingCaptionBackend()

    backfill_captions(conn)
    _drain_captions(conn, derived, backend)

    assert _caption_of(conn, stuck_id) == CAPTION["caption"]
    assert tribute_candidates(conn, OWNER) == [PersonPhotos(id=person, name=ANNA, photos=3)]




def test_a_caption_skipped_for_a_missing_thumbnail_heals_once_the_thumbnail_exists(conn, tmp_path):
    derived = LocalStorage(tmp_path / "thumbs")
    _heal_photo(conn, STUCK_ID, thumbnailed=False)
    _job(conn, STUCK_ID, "pending")
    backend = HealingCaptionBackend()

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


def _captioned_clip(ctx, tmp_path):
    clip = make_clip(tmp_path / "src" / "trip.mp4", ("red", "green", "blue"), 7.0)
    result = receive_clip(ctx.conn, ctx.originals, clip, rel_path="Trip/trip.mp4")
    assert result.created is True
    process_library(ctx)
    return result.photo_id


def test_search_finds_a_clip_by_the_caption_of_a_later_frame(media_ctx, color_models, tmp_path):
    clip_id = _captioned_clip(media_ctx, tmp_path)

    found = candidates(media_ctx.conn, FakeEmbedder(), 1, Query(text="field", k=5))

    assert found.count(clip_id) == 1
    assert keyword_search(media_ctx.conn, 1, "field", 10) == [clip_id]
    assert keyword_search(media_ctx.conn, 1, "sea", 10) == [clip_id]


def test_re_captioning_a_clip_replaces_its_old_frame_captions_in_search(
    media_ctx, color_models, tmp_path
):
    clip_id = _captioned_clip(media_ctx, tmp_path)
    color_models.words["blue"] = "boat"

    reprocess_one(media_ctx.conn, clip_id, "caption")
    process_library(media_ctx)

    assert keyword_search(media_ctx.conn, 1, "boat", 10) == [clip_id]
    assert keyword_search(media_ctx.conn, 1, "sea", 10) == []
