# PLAN 32 — TECH-67: tributes

- **Issue:** TECH-67 — https://linear.app/sadensmol/issue/TECH-67
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §6 (`groups.params`), §11 (*Tributes* and the
  composition flowchart), §11.1 (a tribute's film), §13 (`/organize`);
  `docs/memories.md` (*Cost and rebuild*).
- **Builds on:** plan 07 (memories), plan 24 (the memory film), plan 28 (people own face
  groups).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

Organize could group the library by date, camera, place and into memories, but it
could not tell a story about one person. A tribute is a funny, birthday-style story
about one person, made from the photos their face is in, and its film is bright and
funny too.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | Name it Tribute, «Посвящение» in Russian. | The issue asked for a good term. |
| D2 | A tribute is a `groups(kind='memory')` row with `params.kind = "tribute"`, `person_id` and `person_name`. | The film, notes, narration drafts, Retell and chat search all key on memory ids; no new table. |
| D3 | The rebuild swap, the stale signature and the Memories grid leave tributes out; keys stay one `memory-<index>` order. | A rebuild must not lose a tribute and its notes; one order keeps `/feed/<key>` and chat links working. |
| D4 | A separate **Tributes** dropdown entry, after Memories. | The create control and the tribute cards stay together. |
| D5 | Only the person's captioned photos; at most 24, spread evenly oldest → newest. | The writing call reads captions; 24 lines fit the 2048-token Jetson context. |
| D6 | One tribute per person; Retell refreshes it. | No memory can be deleted by hand, so repeated creates would pile up. |
| D7 | A tribute film is always `high` energy, and the story pass is told it is a funny tribute to the person. | The issue asks for a bright, funny video. |
| D8 | The tribute job has its own state with stage, percent and Cancel; a second Create cancels the running job and runs next. | CLAUDE.md: long jobs need progress and Cancel, and no dead-end refusal. |
| D9 | One tone only: funny and birthday-style. | The issue says such stories are mostly for birthdays. |

## 3. Steps

1. **Store** — `albums/memory_store.py`: `Memory.person_id` / `person_name`,
   `add_tribute`, `tribute_person`; `replace_memories`, `stored_signature` and the stored
   count skip tributes.
2. **Write** — `albums/tribute.py`: `tribute_photos`, `tribute_candidates`,
   `compose_tribute` (one writing call, the name in the title, the Russian text, a
   cancel check between calls).
3. **Retell** — `albums/memories_build.py:rebuild_memory` retells a tribute as a tribute.
4. **Grid** — `albums/tributes.py:TributesOrganizer`; the Memories organizer skips
   tributes; the film close, Retell redirect, film-row polling and photo close go to the
   grid of the memory's kind.
5. **Job** — `web/tributes_api.py`: create, progress, Cancel; the picker on
   `organize.html`.
6. **Film** — `feed/build.py`, `feed/director.py`, `feed/story.py`: `high` energy and the
   tribute tone in English and Russian.
7. **Russian UI** — `i18n/ru.json`.

## 4. Tests

`tests/test_tribute_qa.py`, `tests/test_tribute_store_qa.py`,
`tests/test_web_tributes_qa.py`, `tests/test_feed_tribute_qa.py`,
`tests/i18n_qa/test_tributes_ru_qa.py`, `tests/test_design_docs_tributes_qa.py`. The
tone of the words and the film is checked by hand on the live app.
