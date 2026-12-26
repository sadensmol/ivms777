# PLAN 40 — TECH-186: Make video animates the shots with anemica

- **Issue:** TECH-186 — https://linear.app/sadensmol/issue/TECH-186
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §1, §2, §4.1 (the video model), §5 (diagram), §5.1
  (`/video/*`), §6 (`videos`), §8.1, §11 (diagram), §11.2, §13, §14.
- **Builds on:** plan 33 and TECH-85 (Make video with a local model), anemica's film job
  API (TECH-181, TECH-182).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

Make video animated every shot with LTX-Video 2B in the models service: 18 GB, never on
the jetson, and never measured. TECH-186 sends the film to **anemica**, our own service,
which animates every shot with Wan 2.2 on a Vast.ai GPU rented for that one job. The film
page names each stage of the job, Cancel stops the rented GPU, and the clips are joined
with the voice and the music as before.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | Replace LTX-Video: its child, unit, catalog entry, weights entry and `diffusers` go. | One video path; the local model never fit the jetson. |
| D2 | Only the models service talks to anemica and to R2, through `/video/spec` and `/video/films`. | The one inference gateway (CLAUDE.md), and the secrets stay in one process. |
| D3 | One anemica job per film; `app` owns it and polls it every 5 s. | anemica chains long shots and keeps the GPU for the whole film. |
| D4 | The job id is stored on the `running` attempt; Cancel, a failure while the job runs and an app restart cancel the job. | A rented GPU costs money. |
| D5 | The clips are read from R2 with a read-only token, an S3 GET signed with SigV4 over `httpx`. | anemica's API serves no video; no new dependency. |
| D6 | A shot goes out as whole seconds, rounded up, 1 to 30; photos at most 832 px. | anemica's limits; the stitch trims or holds the last frame. |
| D7 | Make video is offered on every profile when the five secrets are set, else the film page says no video service is set up. | The secrets are the only switch. |
| D8 | Five status errors in a row are tolerated; the sixth fails the video and cancels the job. | A short network blip must not throw away a paid job. |

## 3. Steps

1. Design first: §1 and §2 name the one exception, §4.1 the video service, §5.1 the
   routes and the secrets, §6 the job id, §8.1 drops the video unit, §11.2 the stages
   and the cancel rules, both diagrams. `AGENTS.md` gets the four lasting rules.
2. `animation/anemica.py`: `AnemicaClient` (start, status, cancel; job ids checked as
   UUIDs; reasons free of secrets; the `httpx` request log kept at WARNING) and
   `R2Reader` (SigV4 GET).
3. `config.py`: the six `IVMS777_ANEMICA_*` settings and `anemica_ready`;
   `modelsvc/backends/__init__.py` builds the client and the reader when ready.
4. The models service: `catalog.VIDEO_SERVICE` limits; `CompositeBackend` and
   `FakeBackend` film job methods; the `/video/*` routes with 422, 404, 502 and 503;
   `/video/clip`, the video unit and LTX-Video removed.
5. `inference/models_client.py`: `video_spec`, `start_film`, `film_status`,
   `cancel_film`, `film_clip`.
6. `feed/video.py`: one film job, the named stages, a progress that never goes back,
   the cancel rules; `feed/video_store.note_job` and `running_jobs`.
7. `web/app.py`: offering by `video_spec`, the "no video service set up" sentence, the
   start-up cancel of interrupted jobs; the Russian strings.
8. Compose, Makefile, README and `docs/models.md`.

## 4. Verification

The QA tests of TECH-186 (`tests/test_video_build_qa.py`,
`tests/test_modelsvc_video_qa.py`, `tests/test_web_video_qa.py`,
`tests/test_video_catalog_qa.py`) and the whole suite with `uv run pytest`. A real job on
anemica is the owner's check: it needs the secrets and costs money.
