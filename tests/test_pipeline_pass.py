"""The drain pass must be resilient to an unavailable embedder/inference backend.

Regression for the jetson failure where the app/worker could not init CUDA
(RuntimeError 801): building the SigLIP embedder eagerly at the top of the drain
blocked the GPU-free thumbnail stage too, so uploaded photos never got a
`thumb_key` and never appeared in the library (§8: stages are independent)."""

import hashlib

import pytest

from embedding.fakes import FakeEmbedder
from ingest import video
from ingest.jobs import reprocess
from ingest.pipeline import drain_pass
from ingest.vocab import load_vocab, seed_tags
from search.keyword import keyword_search
from search.semantic import search_photos
from storage.keys import content_key
from tests.factories import receive_clip
from tests.fixtures import ColorEmbedder, jpeg_bytes, make_clip, process_library
from web.app import VOCAB_PATH
from web.deps import build_context


@pytest.fixture
def ctx(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return build_context(settings)


def _uploaded_photo(ctx, content_hash="ab" * 32):
    # A received-but-unprocessed photo: bytes stored, row inserted, thumbnail job
    # pending — exactly the state after /api/upload/finish, before any drain.
    ctx.originals.write(content_key(content_hash, ".jpg"), jpeg_bytes())
    pid = ctx.conn.execute(
        "INSERT INTO photos(owner_id, content_hash, storage_key, created_at, updated_at)"
        " VALUES (1, ?, ?, '2026-01-01', '2026-01-01')",
        (content_hash, content_key(content_hash, ".jpg")),
    ).lastrowid
    ctx.conn.execute(
        "INSERT INTO jobs(photo_id, stage, status, updated_at)"
        " VALUES (?, 'thumbnail', 'pending', '2026-01-01')",
        (pid,),
    )
    return pid


def test_thumbnail_stage_runs_even_when_the_embedder_is_down(ctx, monkeypatch):
    from config import Settings
    pid = _uploaded_photo(ctx)

    def boom(self):
        raise RuntimeError("Unexpected error from cudaGetDeviceCount ... Error 801")

    monkeypatch.setattr(Settings, "build_embedder", boom)
    drain_pass(ctx, load_vocab(VOCAB_PATH))  # must not raise
    thumb = ctx.conn.execute("SELECT thumb_key FROM photos WHERE id = ?", (pid,)).fetchone()
    assert thumb["thumb_key"] is not None    # photo is now visible in the library
    status = ctx.conn.execute(
        "SELECT status FROM jobs WHERE photo_id = ? AND stage = 'thumbnail'", (pid,)
    ).fetchone()["status"]
    assert status == "done"


def test_full_pass_processes_when_the_embedder_is_available(ctx):
    # With the fake embedder (settings default in tests), the whole pass runs and
    # the photo is both thumbnailed and embedded.
    pid = _uploaded_photo(ctx)
    drain_pass(ctx, load_vocab(VOCAB_PATH))
    assert ctx.conn.execute(
        "SELECT thumb_key FROM photos WHERE id = ?", (pid,)
    ).fetchone()["thumb_key"] is not None
    embedded = ctx.conn.execute(
        "SELECT status FROM jobs WHERE photo_id = ? AND stage = 'embed'", (pid,)
    ).fetchone()
    assert embedded["status"] == "done"


def test_a_pass_repairs_a_legacy_embedding_model_stamp(ctx):
    # An already-embedded photo stamped with the old config constant. The pass has
    # no embed work to do for it, and must still put the label right (§4.1) — the
    # photo page reads this column.
    pid = _uploaded_photo(ctx)
    ctx.conn.execute(
        "UPDATE photos SET embedding_model = 'siglip2-so400m-patch14-384' WHERE id = ?",
        (pid,),
    )

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    assert ctx.conn.execute(
        "SELECT embedding_model FROM photos WHERE id = ?", (pid,)
    ).fetchone()["embedding_model"] == "fake"


def test_the_caption_vector_pass_names_the_selected_text_embedder(ctx, monkeypatch):
    # The §9 caption vectors must be embedded under the name of the model the
    # `text_embed` slot holds (§4.1), not `settings.text_embed_model` — that is only
    # the env fallback, and its family decides the task prefix
    # (`embedding/caption_text.py`), so a stale name prefixes documents for a model
    # the service is not running.
    from db.settings import APP_SCOPE, set_setting
    from ingest import pipeline

    pid = _uploaded_photo(ctx)
    ctx.conn.execute("UPDATE photos SET caption = 'a cat on a sofa' WHERE id = ?", (pid,))
    set_setting(ctx.conn, APP_SCOPE, "model_slot.text_embed", "qwen3-embed-0.6b")
    named: list[str] = []
    monkeypatch.setattr(
        pipeline, "backfill_caption_vectors",
        lambda conn, client, model, **kw: (named.append(model), 0)[1],
    )

    drain_pass(ctx, load_vocab(VOCAB_PATH))

    assert named == ["qwen3-embed-0.6b"]  # the STORED slot, not the env fallback


def test_idle_pass_never_builds_an_embedder(ctx, monkeypatch):
    # No photos at all → nothing pending in embed/taxonomy/caption → drain_pass must
    # not build an embedder / models client (which would reach the `models` service
    # and load SigLIP). Load-on-demand lives in the service conveyor (plan 18); an
    # idle poll stays model-free.
    def _boom(*args, **kwargs):
        raise AssertionError("idle pass must not build a model client")

    cls = type(ctx.settings)
    monkeypatch.setattr(cls, "build_embedder", _boom)
    monkeypatch.setattr(cls, "build_models_client", _boom)
    monkeypatch.setattr(cls, "build_inference_client", _boom)

    drain_pass(ctx, load_vocab(VOCAB_PATH))  # empty library → no model work


def test_drain_pass_has_no_coordinator_param():
    import inspect

    from ingest.pipeline import drain_pass as dp

    assert "coordinator" not in inspect.signature(dp).parameters


def _clip_wav(seconds=6.0, rate=48000) -> bytes:
    # A mono PCM-16 tone at 48 kHz: the clip contract of `add_example` (D21).
    import io
    import math
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(
            int(6000 * math.sin(2 * math.pi * 220 * i / rate)).to_bytes(2, "little", signed=True)
            for i in range(round(seconds * rate))
        ))
    return buffer.getvalue()


def test_a_pass_drains_a_pending_voice_deletion_even_when_the_embedder_is_down(ctx, monkeypatch):
    # D33: the worker runs the saved-voice deletion outbox in group 1, so a dead
    # embedder never leaves a voice "deleting…" — rows, files and intent all go.
    from config import Settings
    from feed.saved_voices import (
        add_example,
        create_voice,
        pending_voice_deletions,
        request_voice_deletion,
    )

    owner = ctx.settings.owner_id
    voice = create_voice(ctx.conn, owner, "Grandma")
    example = add_example(
        ctx.conn, ctx.voices, owner, voice.id,
        language="en", source="uploaded", data=_clip_wav(),
    )
    cond_key = content_key(hashlib.sha256(b"blob").hexdigest(), ".cond")
    ctx.voices.write(cond_key, b"blob")
    ctx.conn.execute(
        "INSERT INTO voice_conditionings(example_id, model_key, revision, storage_key, created_at)"
        " VALUES (?, 'voxcpm2', 'rev1', ?, '2026-01-01')",
        (example.id, cond_key),
    )
    assert request_voice_deletion(ctx.conn, owner, voice.id)
    _uploaded_photo(ctx)  # embed work pending → the pass tries to build the embedder

    def boom(self, conn=None):
        raise RuntimeError("Unexpected error from cudaGetDeviceCount ... Error 801")

    monkeypatch.setattr(Settings, "build_embedder", boom)
    drain_pass(ctx, load_vocab(VOCAB_PATH))  # must not raise

    assert ctx.conn.execute("SELECT 1 FROM saved_voices WHERE id = ?", (voice.id,)).fetchone() is None
    assert ctx.conn.execute("SELECT COUNT(*) FROM voice_examples").fetchone()[0] == 0
    assert ctx.conn.execute("SELECT COUNT(*) FROM voice_conditionings").fetchone()[0] == 0
    assert not ctx.voices.exists(example.storage_key)
    assert not ctx.voices.exists(cond_key)
    assert pending_voice_deletions(ctx.conn) == 0


def _indexed_clip(ctx, tmp_path):
    clip = make_clip(tmp_path / "src" / "trip.mp4", ("red", "green", "blue"), 7.0)
    result = receive_clip(ctx.conn, ctx.originals, clip, rel_path="Trip/trip.mp4")
    assert result.created is True
    return result.photo_id, clip.read_bytes()


def _original(ctx, photo_id):
    key = ctx.conn.execute(
        "SELECT storage_key FROM photos WHERE id = ?", (photo_id,)
    ).fetchone()["storage_key"]
    return ctx.originals.read(key)


def _frame_index(ctx, photo_id):
    samples = [row["sample_index"] for row in ctx.conn.execute(
        "SELECT sample_index FROM video_frames WHERE photo_id = ? ORDER BY sample_index",
        (photo_id,),
    )]
    vectors = ctx.conn.execute("SELECT count(*) FROM video_frame_vec").fetchone()[0]
    return samples, vectors


def test_a_clip_deferred_by_an_embedder_outage_is_indexed_once_the_models_are_back(
    ctx, color_models, monkeypatch, tmp_path
):
    from config import Settings

    photo_id, original = _indexed_clip(ctx, tmp_path)

    def boom(self, conn=None):
        raise RuntimeError("Unexpected error from cudaGetDeviceCount ... Error 801")

    monkeypatch.setattr(Settings, "build_embedder", boom)
    process_library(ctx)
    embed = ctx.conn.execute(
        "SELECT status FROM jobs WHERE photo_id = ? AND stage = 'embed'", (photo_id,)
    ).fetchone()
    assert embed["status"] == "pending"
    assert _original(ctx, photo_id) == original

    monkeypatch.setattr(
        Settings, "build_embedder", lambda self, conn=None: (ColorEmbedder(), "fake")
    )
    process_library(ctx)

    assert search_photos(ctx.conn, FakeEmbedder(), 1, "blue", 5) == [photo_id]
    assert _frame_index(ctx, photo_id) == ([0, 1, 2], 3)
    assert _original(ctx, photo_id) == original


def test_reprocessing_a_clip_twice_keeps_one_frame_index_and_the_original(
    ctx, color_models, tmp_path
):
    photo_id, original = _indexed_clip(ctx, tmp_path)
    process_library(ctx)

    for _ in range(2):
        reprocess(ctx.conn, 1, "embed")
        process_library(ctx)

    assert _frame_index(ctx, photo_id) == ([0, 1, 2], 3)
    assert search_photos(ctx.conn, FakeEmbedder(), 1, "blue", 5) == [photo_id]
    assert _original(ctx, photo_id) == original


def test_a_clip_received_after_the_preparation_step_still_gets_its_tags_and_frame_captions(
    ctx, color_models, tmp_path
):
    # rv1-b1: the app's inline pass (no clip preparation) completed taxonomy and caption
    # before the clip had frames, and nothing ran them again once the frames came.
    vocab = load_vocab(VOCAB_PATH)
    seed_tags(ctx.conn, vocab)
    photo_id, _ = _indexed_clip(ctx, tmp_path)

    drain_pass(ctx, vocab, prepare_videos=False)
    process_library(ctx)

    tags = ctx.conn.execute(
        "SELECT count(*) FROM photo_tags WHERE photo_id = ?", (photo_id,)
    ).fetchone()[0]
    assert tags > 0
    assert keyword_search(ctx.conn, 1, "sea", 10) == [photo_id]


def test_a_pass_makes_photo_thumbnails_before_clips_and_starts_no_clip_past_its_budget(
    ctx, color_models, monkeypatch, tmp_path
):
    # rv1-b3: every pending clip transcode ran before the first photo thumbnail.
    for name, color in (("a.mp4", "red"), ("b.mp4", "blue")):
        clip = make_clip(tmp_path / "src" / name, (color,), 2.0)
        receive_clip(ctx.conn, ctx.originals, clip, rel_path=f"Trip/{name}")
    photo_id = _uploaded_photo(ctx)
    monkeypatch.setattr("ingest.pipeline.CLIP_PREPARE_BUDGET_S", 0, raising=False)
    photo_thumb_at_clip_start = []
    prepare = video.prepare_video

    def watching(*args, **kwargs):
        photo_thumb_at_clip_start.append(ctx.conn.execute(
            "SELECT thumb_key FROM photos WHERE id = ?", (photo_id,)
        ).fetchone()["thumb_key"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(video, "prepare_video", watching)
    process_library(ctx)

    assert photo_thumb_at_clip_start
    assert None not in photo_thumb_at_clip_start
    prepared = ctx.conn.execute(
        "SELECT count(*) FROM photos WHERE media_type = 'video' AND playback_key IS NOT NULL"
    ).fetchone()[0]
    assert prepared == 1
