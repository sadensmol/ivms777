# Testing

The testing strategy for the app. Design lives in `docs/design.md`; this file is
how that design is verified.

- Inference and embedding sit behind protocols with deterministic fakes. The
  fake embedder returns a hash-derived unit vector, so similarity is
  reproducible. The whole pipeline, search, grouping, and chat context assembly
  test in milliseconds with no model weights and no network.
- Fixture images are generated with PIL at test time, including EXIF, so the
  repository carries no binary test data. Fixture clips are generated the same way
  with the bundled ffmpeg (`tests/fixtures.py` `make_clip`): solid-colour scenes,
  QuickTime date and camera tags, a display rotation, or audio only. A colour
  embedder and caption backend (`ColorEmbedder`, `ColorCaptionBackend`) stand in for
  the models service at its HTTP contract, so clip search and captions are tested
  with no model.
- Integration tests run the full pipeline over ~20 generated images against a
  temporary SQLite file with `sqlite-vec` loaded.
- Repository tests assert that every user-scoped query filters on `owner_id`,
  including a test that a second owner's photos never appear in the first
  owner's results.
- One optional, explicitly-marked test loads the real SigLIP model and asserts
  that a picture of a beach ranks above a picture of a keyboard for the query
  "beach". Skipped by default.
- Route tests use FastAPI's `TestClient` and assert on status codes, JSON, stored state,
  headers, and the visible text, form controls and links of the parsed page
  (`tests/pages.py`), never on raw HTML strings.
- Upload is tested end to end through `TestClient`: probe returns only unknown
  hashes, a body whose bytes do not match the declared hash is rejected, the
  same file sent twice creates one `photos` row and two `photo_sources` rows.
- Plan building is a pure function and tests as such — albums in, a plan document
  out — per organizer, including folder-name sanitizing, duplicate album titles,
  collision suffixes, `_unsorted/`, and the memory rules (event owns the file,
  theme folders carry only `description.txt` + `photos.txt`).
- The memory film tests entirely offline. Its **signals** and **director** are pure
  functions — rows in, an `Edit` out — so every craft rule (motion axis from
  orientation, burst detection, hero holds, chapter dips, the grade, the pacing curve)
  is asserted directly with no model. The **story pass** is tested against a stub
  client, including the case where the model returns junk and the film must still
  play. `FakeBackend.speak`/`music` return
  **real, parseable WAV bytes**, so `duration_seconds` measures a true length and the
  "stretch the slideshow to outlast the narration" rule is tested for real. A slot
  set to `off` is covered too: the prepare job must still produce a playable feed
  when the voice, the music, or both answer 503. No `audio/` module imports torch or
  a model library at module level, so tests import `audio/` under a plain `uv sync`.
  They run its pure parts against fakes: a fake model, a fake `torch` or
  `huggingface_hub` module, `pickle` in place of `torch.save`. No test imports
  `audio/kokoro_voice.py` or `audio/musicgen.py`; those two children run only on a
  machine with the `models` extra.
- The offline weight lookup (design §4.1, `tests/test_snapshots.py`, and the face load
  in `tests/test_face_model.py`) runs the REAL `huggingface_hub`, a `dev` dependency at
  the locked version, with sockets refused: each test writes a cache in the library's
  own layout (the snapshot files and the saved repo file list) holding only what the
  download fetches, for every pinned entry. A faked Hub library alone never proves that
  a model loads: it let the face lookup that refused a partial snapshot pass.
- The board smoke step (`tests/test_smoke_models.py`) runs against the real models HTTP
  surface (`create_models_app`) over the jetson `FakeBackend`, so each of its five
  requests meets the endpoint's own checks; the step itself runs only on the board.
- The share-link player (design §11.4) tests offline in `tests/player/`: the player
  on its own over `share_links` rows (JWT links that do not work, the stored token
  refused, the password form and unlock, the people-name rule, the headers), the
  address `/shares` copies against a fake cloudflared `/quicktunnel` server, and a fresh
  interpreter that proves the player imports no `web.app` and no model library. A real
  tunnel is checked by hand.
- `ivms777-sync watch` tests (`tests/test_sync_watch.py`, `tests/test_sync_cli.py`)
  drive `Watcher.poll` and `main` over real `tmp_path` folders against the real upload
  and login routes, through an `httpx.MockTransport` that forwards to a FastAPI
  `TestClient`. They inject timeouts, 5xx answers and file changes, patch `time.sleep`
  to stop the loop, and compare a snapshot of the folders before and after.
- `ivms777_sync` stage-2 tests (planned) build a real directory tree in `tmp_path` and run `apply`
  against a plan fixture, then assert the tree matches the plan exactly. Every such
  test also runs `undo` and asserts the tree is byte-identical to how it started.
- Failure injection covers the paths that can lose data: a crash between journal
  write and rename, a target that already exists, a file modified between the walk
  and the move, and a cross-filesystem move whose copy is truncated.
- Tests and their helpers live with their feature (one test file per feature, no
  ticket or QA-round files). No test reads project source, configuration or docs:
  rules about those files run as lint. `make lint` runs, after `ruff check`:
  - `scripts/check_model_boundaries.py`: one model process (§5.1);
  - `scripts/check_feed_shader.py`: every catalogue effect and transition has a
    shader branch, the GLSL `FRAG` literal is whole, no GLSL call precedes its
    declaration (§11.1);
  - `scripts/check_translations.py`: every marked text has its Russian text (§13.2);
  - `scripts/check_app_image.py`: the `Dockerfile` and the wheel ship every package
    the app, worker and player import (§5);
  - `scripts/check_player_deployment.py`: the player publishes no host port, depends
    on no service, and runs always with cloudflared (§11.4, `AGENTS.md`).

  Each tool takes `--root` and is tested over synthetic trees:
  `tests/test_one_model_process_gate.py` (which also keeps the runtime import check)
  and `tests/test_project_lint.py`.
