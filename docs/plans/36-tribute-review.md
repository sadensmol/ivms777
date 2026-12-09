# PLAN 36 — TECH-89: tribute review, suggested stories, several tributes per person

- **Issue:** TECH-89 — https://linear.app/sadensmol/issue/TECH-89
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §3.2 (the suggestion job per account), §6 (`params.prompt`),
  §11 (*Tributes* and the composition flowchart), §11.1 (a tribute's first film idea),
  §13 (`/organize` and the review page); `docs/memories.md`, `docs/ui.md`.
- **Builds on:** plan 32 (tributes), the film's idea (`feed/ideas.py`).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A tribute was made in one click: the app chose up to 24 photos and always told the same
funny birthday story, and a person could have only one. Now the owner reviews the
person's photos first, gets suggested stories, edits one, and the tribute is told from
the chosen photos only, led by that story. The story is shown again as the film's idea.
A person can have several tributes.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | A review page `GET /organize/tributes/new?person_id=` is a leaf of the Tributes grid; a create that posts only the person still works as before. | The issue asks to review photos first; §13.1 grid → leaf; old callers post only `person_id`. |
| D2 | Suggestions are their own background job, one per account, apart from the writing job; a new request cancels the account's old one. | Long jobs need progress and Cancel; a review page must never cancel a tribute being written. |
| D3 | Three suggestions, written in the account's UI language, kept in memory only. | The owner edits the story in the language they read; the film idea takes any language. |
| D4 | The story (or the description when there is none) becomes the new tribute's film idea. | The Prepare form already shows a stored idea in an open Customize fold. |
| D5 | Retell of a tribute keeps its own photos and its story. | The owner chose them; picking the photos again would undo that choice. |
| D6 | The story leads the writing call; funny and birthday-style stays the default tone. | Different tributes for one person need different stories (replaces plan 32 D9). |
| D7 | 2 to 24 chosen photos, a story of at most 1000 characters, refused with 422 and a reason. | The smallest context and the idea cap (`MAX_IDEA_CHARS`). |
| D8 | Several tributes per person. | Replaces plan 32 D6. |
| D9 | The review form posts `choice`; Create is a fetch POST that goes up like ×. | No box checked must not mean the default 24; history stays `[grid, leaf]` (§13.1). |

## 3. Steps

1. **Store** — `albums/memory_store.py`: `Memory.prompt`, `params.prompt`, `tribute_prompt`.
2. **Writer** — `albums/tribute.py`: `person_tribute_photos`, `suggest_tribute_prompts`,
   `compose_tribute(prompt=…)`; `tribute_candidates` keeps people who have a tribute.
3. **Retell** — `albums/memories_build.py:_retell_tribute` keeps photos and story.
4. **Web** — `web/tributes_api.py`: the review page, the suggestion job, the create
   checks, the story as the film idea; `web/templates/tribute_review.html`,
   `web/templates/_tribute_stories.html`, the picker in `organize.html`.
5. **Russian UI** — `i18n/ru.json`.

## 4. Tests

`tests/test_tribute_review_qa.py`, `tests/test_web_tribute_review_qa.py`,
`tests/i18n_qa/test_tribute_review_ru_qa.py`, `tests/test_design_docs_tribute_review_qa.py`,
and the updated `tests/test_web_tributes_qa.py` and `tests/test_tribute_store_qa.py`. The
tone of the suggestions and stories, the review page layout and its script are checked by
hand on the live app.
