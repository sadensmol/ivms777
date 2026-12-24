# Ingest pipeline — stages, residency, reprocessing

The exact per-stage mechanics, the in-process residency guard, the reprocess
endpoints, self-healing backfills, failure handling, and the plan gate. Design
§8 carries the stage sequence and the draining invariant; this file is the detail.
Section references point into `docs/design.md`.

## Stages

Stages run per photo, each recorded in `jobs`. The worker drains pending jobs stage
by stage. Killing the container and restarting resumes exactly where it stopped.

0. **receive** — `app` accepts an uploaded file, verifies its SHA-256 against the
   hash the client declared, stores the original under a content-addressed key,
   reads EXIF, and inserts the `photos` row plus its `photo_sources` row. A hash
   that already exists adds only the source row and queues nothing. This stage runs
   in `app`, synchronously with the request, and is the only work not driven by the
   job queue — everything after it is.
   A camera clip (MP4, MOV, M4V by its suffix) is received from a temporary file on
   disk: it is hashed in chunks, checked for a decodable video stream with the
   bundled ffmpeg (else refused, 415, with nothing stored; so is a clip that declares
   more than 3 hours or a frame larger than 7680 × 4320; every ffmpeg call on an
   upload forces the QuickTime/MP4 demuxer, the `file` protocol and that `-max_pixels`
   limit), copied in chunks under
   its content key, and recorded as `media_type = 'video'` with its duration, upright
   size, capture date and camera from the container (`ingest.receive.receive_file`).
   It queues every stage below except `faces`.
1. **facets** — derive queryable facets from the stored EXIF (§6.2).
1b. **video_prepare** — clips only, no model (`ingest/video.py`). ffmpeg cuts
   `min(12, max(1, ceil(seconds / 10)))` upright JPEG samples at the midpoints of
   equal spans into `video/<hash>/frame-v1-<i>.jpg`, then makes the browser copy
   `video/<hash>/playback-v1.mp4` (H.264 + AAC, fast start, ≤ 1280 px, ≤ 30 fps, no
   upscale, metadata dropped; a wall-clock deadline of 20 s per clip second, at least
   10 minutes and at most 12 hours, kills a stalled transcode; the output stops at the
   declared length plus 2 s and at 64 MB plus 4 MB per clip second; a clip that
   declares more than 3 hours or a larger frame is refused; a run that reaches its
   deadline fails at once, with no retry), and records the `video_frames` rows and
   `photos.playback_key`. It updates `jobs.progress`, stops on a cancel, and records
   nothing when the clip was cancelled or deleted meanwhile. A re-run that replaces
   frames queues the frame stages again. The inline drain of upload finish skips it.
   A pass drains `thumbnail` first, then prepares clips and starts none after 60 s
   (`CLIP_PREPARE_BUDGET_S`; the clip running then finishes), then drains `thumbnail`
   again for the new posters.
   After these drains, `fail_blocked_clip_stages` fails each pending clip stage whose
   input stage failed for good (`jobs.CLIP_STAGE_INPUTS`), down the whole chain, so a
   clip whose preparation failed ends `failed` with Resume and no stage left pending.
   The SigLIP group runs only for `embed` or `taxonomy` jobs that can run now
   (`jobs.runnable_count`): a clip not yet prepared never makes a pass build the
   embedder and embed the vocabulary.
2. **thumbnail** — two sizes (320 px grid, 1600 px detail) written to storage. HEIC
   via `pillow-heif`. A clip's thumbnails are cut from its poster, sample 0; until
   it exists the job waits with no attempt counted.
3. **embed** — SigLIP 2 image embedding, batched, written to `photo_vec`. A clip's
   samples go to the image endpoint four at a time, one `video_frame_vec` row each;
   the poster's vector is also the clip's `photo_vec` row.
4. **taxonomy** — SigLIP zero-shot scoring against `vocab.yaml`, plus pixel
   statistics. Fast, runs immediately after embed. A clip with no poster vector or
   thumbnail yet waits, with no attempt counted; a clip's `caption` waits for its
   frames the same way.
5. **caption** — the `worker` calls the `models` service's `POST /caption` (§5.1)
   with one photo's thumbnail; the service's `CaptionBackend` (`OpenAICaptioner`,
   §4) POSTs an OpenAI `/v1/chat/completions` request with the image to
   `llama-server` (mac/jetson) / vLLM (cloud) and returns a caption sentence
   (title/description), written straight to the DB, then rebuilds the FTS row. It
   writes **no tags** — tags are owned entirely by the SigLIP taxonomy stage (§7).
   A clip gets one `/caption` call per sample, each stored on its `video_frames`
   row; the clip's caption is the samples' captions in time order (`m:ss caption`
   per line) and its title and description are the poster's. All calls finish
   before anything is written, so a failure keeps the old captions whole.
   Slowest stage, runs last.

The caption's §9 text embedding is a **separate step, not part of the caption
stage** (pipeline group 2c): `backfill_caption_vectors` embeds every captioned
photo that still has no vector, in ONE batch, with the dedicated text embedder
(`nomic-embed-text-v1.5`, in-process in the `models` service, §4) into
`photos.caption_vec`. It is its own step (a different model from SigLIP and from the
caption call) so it is never interleaved per-photo with captioning. A caption
written this pass gets its vector this pass or the next; a library captioned before
the column existed backfills the same way — no re-caption needed.

6. **faces** — the last stage (design §8), drained after `caption_embed` in a guarded
   group of its own (`ingest/faces.py`). For each photo with a pending `faces` job the
   handler opens the original upright (EXIF rotation applied, RGB), shrinks its long
   edge to the face entry's `input_edge` (1280, design §4.1), and calls the `models`
   service's `POST /faces/detect` (design §5.1) through
   `ModelsClient.detect_faces`. In one transaction it replaces that photo's faces
   (box in 0..1, score, vector, `model` = `<key>@<revision>`): an old face whose box
   overlaps a new one by an intersection over union of 0.5 or more is kept and updated
   in place, with its group and pin; the other old faces are deleted. It puts each
   face found for the first time into a group: the owner's group whose mean face vector has
   the highest cosine similarity with it, when that similarity reaches
   `match_threshold` (0.5, env-overridable in `config.py`); else a new `face_groups`
   row. A pinned face never moves. A face that joins a group attached to a person (a
   `people` row, design §6) is that person at once. A photo with no face completes with no rows.

**Stages are drained in order across the whole library, not per photo.** Every
photo is embedded and scored before any photo is captioned. This keeps the Jetson
profile viable: the SigLIP-using stages (`embed`, `taxonomy`) call `/embed/image`
and `/tag`, and the `caption` stage calls `/caption` — two calls that **never hold
the GPU at once** inside the `models` service, so 8 GB never has to hold both SigLIP
and the captioner. Draining embed/taxonomy first means search and "show similar"
work across the entire collection within minutes of the upload finishing, while
captions fill in over the following hours.

## In-process residency — the model conveyor

All model work lives in the one `models` service (§5.1), so deciding which heavy
model is loaded right now is an **in-process** concern — the registry + governor +
scheduler of design §8.1 — not a cross-process DB lease. The earlier
`model_lease` table and `models/coordinator.py::ModelCoordinator` (a DB row,
heartbeat thread, and stale-reclaim logic that coordinated the separate `app` and
`worker` processes, back when each loaded its own SigLIP) are gone.
`models/coordinator.py` keeps only a torch-free no-op stub — `RefusedError` and
`LeaseBusyError` (kept only so existing `except (...)` clauses need no edit) and
`NoopCoordinator.require()`, a nullcontext — so `app`/`worker` call sites
(`ctx.make_coordinator(...).require("CHAT")`, `.require("SEARCH")`,
`.require("MEMORY_REBUILD")`, `_lease(coordinator, "INGEST_EMBED")`, §10/§11) need
no edit even though there is nothing left for them to coordinate: `app` and `worker`
hold no models, so `require()` now loads nothing, refuses nothing, and never raises.

Since plan 18 the ensure-loaded guard is a **conveyor**: a `MemoryGovernor`
(`modelsvc/governor.py`) over a `ModelRegistry`, driven by a `Scheduler`. A
sub-backend never loads its model directly; `CompositeBackend` names the residency
units an op needs and the scheduler makes them resident first:

```python
self._run(["image_embed"], Priority.INTERACTIVE, "embedding", fn)
```

The units are named by **slot**, not by model (design §4.1), so switching a model
changes nothing here: `image_embed`, `text_embed`, `llm`, `llm_vision`.
`SiglipBackend` routes every `/embed/image`, `/embed/text`, `/tag` and
`/embed/spec` call through `["image_embed"]` — search, chat, memory rebuild, and
ingest embed/taxonomy all look identical from here, an HTTP request against the
same endpoint, so there is no per-caller workload taxonomy the way the old
coordinator needed one. `Priority` is real: interactive ops (search/chat) preempt
queued batch captioning on the single-slot Jetson.

Captioning IS registered — as `llm_vision`, the `llama-server` child's vision mode
(§8.1). It is a remote HTTP call, but the child is ours to start and kill, so its
memory is the governor's business like any other resident.

The old **caption-preemption** path is gone: no `should_preempt`, no
`CaptionPreempted`/503, no `ModelsCaptionPreempted`. A caption is a plain HTTP call
to a supervised child that either returns or errors (and retries like any stage),
and contention is handled by the scheduler's priorities instead. This removed the
`StoppingCriteria` + `threading.Condition` machinery the in-process two-model swap
used to need.

What is resident (the registry's units — `image_embed`, `text_embed`, `llm`,
`llm_vision` — which the bar renders as the model each slot actually holds, e.g.
`gemma4-E2B +vision`, via `models/resources.py::display_names`), which model each
slot holds (§4.1), and the **current in-flight op** (`active` — `embedding` / `tagging` /
`captioning` / `planning` / `chat`, or `null` when idle; tracked by
`modelsvc/activity.py` since the service is the one place that sees every call) are
all reported by `CompositeBackend.resources()` on `GET /resources`, which
`/api/resources` proxies for the **resource bar (§13)**. The `active` step is ground
truth of what the GPU is doing, not a declared intent.

## Failure handling & degradation

Failed jobs retry up to 3 times with the error recorded, then stay `failed` and are
listed in the UI. One bad file never stalls the queue.

**A backend outage never blocks the GPU-free stages, and never fails an upload.** A
drain pass (`ingest/pipeline.py::drain_pass`, shared by the `worker` loop and the
app's inline drain) runs in two groups: first the **GPU/inference-free** stages —
thumbnail, EXIF place facets, folder deletions, saved-voice deletions
(`process_voice_deletions`, §6) — then the **embedder/inference**
stages (embed, taxonomy, caption, and the batched caption_embed), then `faces` in a
guarded group of its own: a `models` service outage (a connect error or connect
timeout, or a 503 because the profile has no face model or its weights are absent) logs,
leaves the `faces` jobs pending with no attempt counted, and never fails the pass. A 500
or a read timeout on one photo fails that photo's job like any other error, so it never
stops the photos after it. The embedder (`RemoteEmbedder`, an HTTP shim over
the `models` service, §5.1) is built **inside the pass**, not eagerly at process
start; if a call through it fails — e.g. the `models` service is unreachable, or its
own CUDA init fails on jetson (the previously observed `RuntimeError 801`, now inside
that service rather than the worker) — the model group is skipped for that pass and
retried on the next, while thumbnails still run. So an uploaded photo **appears in
the library** (the grid shows photos with a `thumb_key`) even while the GPU is down,
and the `worker` keeps looping instead of crashing on startup. For the same reason
the **upload receipt is decoupled from processing**: `/api/upload/finish` records
the upload and returns even if its best-effort inline drain fails — the bytes are
stored, the jobs are queued, and the `worker` drains them regardless. The receipt
succeeding is not a claim that processing is done.

A file rejected at **receive** — hash mismatch, unreadable image, unsupported
format — never becomes a `photos` row. It is counted in `uploads.files_failed` and
reported to the client, which lists it on the upload screen so a failed transfer is
visible rather than silently missing.

## Reprocessing

Originals are kept (§3.2b), so the derived state — thumbnails, embeddings, tags,
captions — can be rebuilt without re-uploading. `POST /reprocess` resets a **range**
of stages (`from_stage` through an optional `to_stage`, inclusive) to `pending` for
the owner's photos; the `worker` re-runs them in `STAGES` order on its next poll.
The `/upload` UI puts a **Reprocess** button on **every stage row** — `thumbnail`,
`embed`, `taxonomy`, `caption`, `caption_embed`, `faces` — and each re-runs **only that one stage**
(`from=to=stage`). So re-tagging after a `vocab.yaml` change never rebuilds
thumbnails, and re-embedding never re-captions; each stage is re-run in isolation.
A Reprocess of `faces` scans every photo again; a face found again keeps its group,
person and "Not this person" pin, and only a face no longer found is lost (design §8).
The `caption` button is styled as a destructive action and confirms first ("can take
hours"), since it alone re-runs the slow vision model. The endpoint still accepts any
range, so a multi-stage re-run — `from=embed to=taxonomy` for a new embedding model —
is one POST away.

**Per-photo reprocess.** `POST /photo/{id}/reprocess` re-runs a single model stage
for one photo — `taxonomy` (re-tag) or `caption` (re-caption) — resetting just that
photo's job to `pending`. It is exposed on the `/photo` page (§13) so a single bad
tagging or caption can be redone without touching the rest of the library. Only the
model-derived stages are offered; `thumbnail` and `embed` are static (the bytes
never change) and are not re-runnable per photo. It redirects back to the photo with
its collection query intact.

**Cancelling a clip.** `POST /photo/{id}/processing/cancel` (owner's clips only, else
404) sets every pending or running stage of the clip to `cancelled` with
`cancel_requested = 1` and redirects to `/upload` (303). A repeated cancel changes
nothing. A running `video_prepare` kills its ffmpeg; `complete` and `fail` never
overwrite a cancelled job. No backfill requeues a cancelled stage; a Reprocess of the
library or of the photo makes it pending again and clears the cancel.
`POST /photo/{id}/processing/resume` (owner's clips only, else 404) resumes ONE
stopped clip: `video_prepare` and every later clip stage become pending with no
attempts, and it redirects to `/upload` (303). `/upload` lists stopped clips with
Resume, and the clip's page shows Resume when no stage of it is pending or running. Clips never
get `faces`, perceptual hashes or stacks, and a reprocess range skips the stages a
media type does not have.

Every stage handler is idempotent — it overwrites its own output — so a reprocess is
safe to trigger at any time. **Self-healing backfills** run automatically each
drain: they queue `thumbnail` for a photo still without one, `embed` for one missing
a vector, `taxonomy` for an embedded-but-untagged photo, `caption` for a
thumbnailed-but-uncaptioned one, `caption_embed` for a captioned photo with no
caption vector, and `faces` for a photo with no `faces` job (`backfill_faces`), or
whose `photos.faces_scan` stamp differs from the declared face detection settings
(design §4.1; queued once, attempts reset) — so a library predating a stage, or a photo whose
thumbnail once failed, heals with no manual action. The caption stage skips a photo
that has no thumbnail yet and finishes its job as `done` with no model call; once the
thumbnail exists, the `caption` backfill queues that photo again with no attempts
counted (a failed, running or pending caption job is left alone). A photo that genuinely can't be
thumbnailed is skipped by the later stages rather than crashing them.

## The plan gate

Stage 2 must not run against a half-processed library, so `/api/plan` reports the
collection as `complete` only when no `pending` or `running` job rows remain for the
owner. It still serves a plan while incomplete, marked as such and flagged in the
Organize preview, and `ivms777-sync` refuses to `apply` one unless
`--allow-incomplete` is passed.
