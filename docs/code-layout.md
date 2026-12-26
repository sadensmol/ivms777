# Code layout

The source tree. Design §14 carries the layout decisions (flat packages, the
standalone sync package, one HTTP client for every profile); this file is the map.

The source uses a **flat layout**: each top-level package sits at the repo root, so
imports are `from web.app import ...`, `from ingest.receive import ...`. There is no
wrapping package directory — the repo is `ivms777`, the code is the root.

```
config.py              # pydantic settings, profile selection
db/
  schema.sql
  connection.py        # connect + versioned migrate
storage/
  base.py              # Storage protocol
  local.py
  keys.py              # content-addressed storage keys
  wav.py               # WAV encode/measure — numpy + stdlib, torch-free on purpose
inference/
  client.py            # OpenAI-compatible HTTP client (llama-server and vLLM)
  prompts.py           # caption, planner, chat templates
  fakes.py
embedding/
  base.py              # Embedder protocol, EMBED_DIM
  vectors.py           # (de)serialize + L2-normalize
  store.py             # photo_vec read/write + KNN
  siglip.py            # real SigLIP 2 (torch, runtime only)
  caption_text.py      # caption-meaning text embedding (task prefixes) (§9)
  text_embedder.py     # in-process nomic text embedder (torch, models-service only)
  fakes.py             # deterministic hash-derived vectors for tests
ingest/
  receive.py           # verify hash, store original, create photo + source rows; receive_file for clips
  video.py             # clips: ffmpeg probe, frame sampling, browser copy, video_prepare stage
  exif.py              # full EXIF capture
  facets.py            # EXIF -> queryable facets
  geocode.py           # offline reverse geocoding: GPS -> city/country

  thumbs.py
  embed.py             # embed stage + backfill
  taxonomy.py          # zero-shot + pixel stats           (plan 04)
  caption.py           #                                    (plan 05)
  faces.py             # faces stage: POST /faces/detect, store faces, group by mean vector (plan 27)
  people.py            # people (own voices and face groups), face groups, names in photos (plans 27, 28)
  worker.py            # job queue driver
  cli.py               # worker entrypoint (python -m ingest.cli)
organize/              # stage 2, server side                (plan 22)
  plan.py              # Album list -> plan document (targets, albums, description.txt)
  names.py             # album title -> safe, deterministic folder segment
search/
  semantic.py          # text->vector KNN, similar photos
  facets.py            # EXIF facet filters + sidebar counts
  tags.py              # model-tag filters + sidebar counts   (plan 04)
  keyword.py / fusion.py                                       (plan 04)
  planner.py                                                   (plan 06)
albums/                # Organize tab — grouping into described albums
  base.py              # Album, Organizer protocol
  by_date.py           # day / month / year grains
  by_camera.py / by_place.py
  memories.py          # organizer: reads stored memory groups        (plan 07)
  memories_build.py    # agentic RAG builder + owner-level worker job  (plan 07)
  registry.py
feed/                  # memory film — offline prepare, thin client (plans 23, 24)
  signals.py           # PURE SQL: per-shot orientation, tags, place, vector
  director.py          # PURE: signals -> Edit (moves, transitions, grade, pacing)
  story.py             # the ONE model call: narration, per-shot lines, music prompt
  language.py          # the feed_language setting (en | ru)
  store.py             # memory_presentations(group_id, language) + audio pruning
  build.py             # the prepare job: signals -> direct -> story -> audio -> row
  narration.py         # the film's narration as passages + the user's edited draft
  rephrase.py          # Ask AI to rephrase the narration: one model call, writes nothing
  saved_voices.py      # saved voices and takes; film_take/reference_for: the take a film speaks from
  voice_hearing.py     # hearing job: Whisper words of each take after save
  voice_likeness.py    # ECAPA speaker similarity of a test, mac only
  voice_preview.py     # the test of one saved voice, spoken as a film speaks it
  voice_bake.py        # bake client, used only by reattach
audio/                 # models-service ONLY — hosts the TTS, music, speech-recognition,
                       #   speaker-embedding and voice-training children (plan 23)
  kokoro_voice.py      # Kokoro-82M TTS (English) in a TorchWorker child (torch)
  silero_voice.py      # Silero v4_ru TTS (Russian) in a TorchWorker child (torch)
  stable_audio.py      # Stable Audio Open 1.0 in a TorchWorker child (torch)
  voxcpm_voice.py      # VoxCPM2 voice copy of a saved voice in a TorchWorker child (torch)
  voxcpm_trainer.py    # LoRA trainer child, bake check only
  whisper_asr.py       # Whisper large-v3 turbo: the words of one take (torch)
  speaker_embed.py     # ECAPA-TDNN speaker embedding of one clip (torch)
  espeak_path.py       # an espeak-ng data path under its 160-byte limit (torch-free)
modelsvc/              # the models service: the one inference gateway (design §5.1)
  voice_bakes.py       # /voice/bakes: the parent side of a bake, runs the voice_train child
chat/                  #                                     (plan 06)
  retrieve.py          # off-topic gate + fusion fallback (via core candidates)
  context.py           # photo ids -> compact grounding block
  history.py           # persisted chat sessions/messages + answer HTML render
i18n/                  # UI language, English or Russian (design §13.2)
  __init__.py          # owner setting, translate / translate_plural, UserMessage refusals
  ru.json              # Russian texts of the server, keyed by the English text
  ru.scripts.json      # Russian texts of the page scripts, sent in the page as JSON
web/
  app.py
  deps.py              # AppContext
  upload_api.py        # /api/upload/*
  voices_api.py        # /voices grid + /voices/{id} leaf: takes, hearing, tests, the voice's person, bake reattach
  people_api.py        # /people grid + /people/{id} leaf: people, Faces to name    (plan 28)
  faces_api.py         # /faces/{id} face-group leaf of People + face crops         (plans 27, 28)
  share_viewer.py      # the /s/<token> viewer pages, served by app AND the player   (plans 31, 38)
  map_api.py           # /map page + /api/map/clusters, /api/map/photos (owner-scoped, no-store)
  map_data.py          # GPS photos -> Web Mercator cells `zoom:x:y`, clusters, a cell's ordered photos
  map_state.py         # the map's URL place (map_lat/lon/zoom/cell/scroll), bounded for a safe return
  templates/
  static/
    i18n.js            # t / tn: the page scripts' lookup of the page's Russian catalog
    upload.js          # picker, batching, progress
    hash-worker.js     # Web Worker: SHA-256, one file at a time
    voices.js          # Voices pages: record or upload a take as a 48 kHz mono WAV, poll jobs
    people.js          # People pages: new person, rename, delete, Remove from this person (plan 28)
    faces.js           # face-group leaf: attach, new person, Not this person      (plan 27)
    feed-gl.js         # memory film player: WebGL2 moves, transitions, grade (plan 24)
    feed.css           # the player's own stylesheet — it does not load app.css
    map.js             # Map page: renderer mount/unmount, cluster layers, selected grid, URL place
    map.css            # Map page layout
    map/               # bundled map files, never fetched from another host — see map/NOTICE.md
                       #   MapLibre GL + worker, pmtiles.js, Protomaps style layers, fonts, sprites,
                       #   world.pmtiles (world overview, tile zoom 0–5)
player/                # share-link player: its own process, read-only DB, no models (plan 38)
  app.py               # the viewer routes of web/share_viewer.py on the internet, /s/<JWT>
vocab.yaml                                                    (plan 04)
scripts/               # voice_*: manual checks against the user's running stack
  voice_check.py       # voice copy of one clip: fresh vs restored conditioning, blind pairs
  voice_bake_check.py  # bake one saved voice into a LoRA adapter and judge it blind
ivms777_sync/          # the source-side CLI — separate package, entry point ivms777-sync
  cli.py               # argument parsing, login, exit codes; ships `watch` today
  watch.py             # Watcher: scan folders, hash stable photos, probe + upload (design §3.2b)
                       # planned for stage 2 (plan 22): plan.py, apply.py, journal.py — apply | undo | verify
compose.yaml           # jetson/cloud only — mac is host-native (design §3.1)
compose.jetson.yaml    # profile overrides
compose.cloud.yaml
tests/
docs/
```

Both `llama-server` (mac/jetson) and vLLM (cloud) expose an OpenAI-compatible API,
so one HTTP client covers every profile. Only `base_url` and the model name differ.

`feed/` and `audio/` sit on opposite sides of the one-model-process line (design
§5.1). `feed/` is a thin client — no torch, covered by the `make lint` boundary check
(`scripts/check_model_boundaries.py`) and the runtime import check in
`tests/test_one_model_process_gate.py` — while `audio/` is models-service-only and,
like `modelsvc/`, exempt from that gate. `storage/wav.py` is the only module both
import, which is exactly why it is numpy + stdlib and nothing more.

`ivms777_sync` imports nothing from `ivms777`. It has no database, no Pillow, no
models — only the standard library plus `httpx` — so it installs on a user's machine
in seconds and runs anywhere Python does. `organize/` runs server-side, turning the
albums an `albums/` organizer already produced into the plan document; the CLI only
executes the paths it is handed, and `apply` needs no network at all.
