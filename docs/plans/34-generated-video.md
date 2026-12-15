# PLAN 34 — TECH-85: real film videos, made on the server and saved to the library

- **Issue:** TECH-85 — https://linear.app/sadensmol/issue/TECH-85
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2 (non-goals), §4.1 (the video model), §5 and §5.1
  (`POST /video/clip`), §6 (`videos`), §8.1 (the `video` unit), §11.1 and §11.2 (Make
  video), §13 and §13.1 (Generated videos and the video leaf); `docs/models.md`,
  `docs/data-model.md`, `docs/ui.md`.
- **Builds on:** plan 24 (memory movie), plan 33 (delete memory).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A memory film was a slideshow of still photographs with effects, and a video file
needed the browser to record it in real time. Make video animates every photograph with
a local video model, joins the clips with ffmpeg on the server and saves the MP4 to the
library as a generated video, kept out of all library processing.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | "Generate without backend" means without the browser. | The issue title says server-side, and the owner asks for local models and ffmpeg. |
| D2 | LTX-Video 2B 0.9.6 distilled through `diffusers`, mac and cloud only. | It takes a photo and a prompt in 8 steps; no candidate fits the jetson's 5000 MB without CPU offload. |
| D3 | A new `videos` table, not rows in `photos`. | 139 queries in 59 modules read `photos`; `memory_presentations` cascades with the memory. |
| D4 | Make video is its own action on a ready film. | Animation takes many minutes, and a film is often regenerated while it is edited. |
| D5 | One video per memory and language; a new one replaces it once finished. | The library always has a usable video, and storage stays bounded with no delete. |
| D6 | Videos and films share the one-job slot and queue. | Both hold large models; a film prepare prunes audio a video reads. |
| D7 | ffmpeg from the `imageio-ffmpeg` wheel. | No image or host needs a system package. |
| D8 | 1280×720, 24 fps, portrait on a blurred fill; cut, dip, dissolve; no burned-in text. | One frame size plays everywhere; the shader transitions have no ffmpeg match. |
| D9 | The WebGL player and its browser Download stay. | Notes and narration editing run on that player. |
| D10 | A video outlives its memory and film. | "Play or download it at any time." |
| D11 | One planner call writes the motion prompts; a template is the fallback. | The video follows the story, images and tags; a failed call never fails it. |
| D12 | Generated videos have their own grid. | The photo grid's filters read photo data a video does not have. |

## 3. Steps

1. Design and docs first (this plan, §2, §4.1, §5, §5.1, §6, §8.1, §11.1, §11.2, §13, §13.1).
2. `models/catalog.py` `VIDEO_MODELS` + `video_model_for`; `pyproject.toml` (`imageio-ffmpeg`
   core; `diffusers`, `sentencepiece` in `models`); `make models` fetches it; the models
   images copy `animation/`; `make up` reloads it.
3. `animation/ltx_video.py` (the child), the `video` unit, `POST /video/clip`, the fake
   backend's still clip, `ModelsClient.video_clip`.
4. `videos` table and `feed/video_store.py`.
5. `feed/motion.py` (camera directions), `feed/stitch.py` (ffmpeg), `feed/video.py` (the job).
6. `web/app.py`: the job kind in the film slot, Make video, its progress and Cancel,
   `/library/videos`, `/video/{id}`, its file and poster; templates; Russian texts.

## 4. Tests

QA's tests: `tests/test_video_store_qa.py`, `tests/test_video_stitch_qa.py`,
`tests/test_video_build_qa.py`, `tests/test_web_video_qa.py`,
`tests/test_video_isolation_qa.py`, `tests/test_video_catalog_qa.py`,
`tests/test_modelsvc_video_qa.py`. No test loads the model: the real model's motion,
speed and memory are checked by hand on the mac stack.
