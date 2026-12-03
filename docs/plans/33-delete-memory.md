# PLAN 33 — TECH-75: delete a memory or a tribute

- **Issue:** TECH-75 — https://linear.app/sadensmol/issue/TECH-75
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §6 (`groups`), §11 (*Deleting a memory or a tribute* and
  the composition flowchart), §13 (the memory card); `docs/ui.md` (memory card);
  `docs/memories.md` (*Cost and rebuild*).
- **Builds on:** plan 07 (memories), plan 32 (tributes).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

The owner could not delete a memory or a tribute, so a person with a tribute could never
get a new one. Delete removes one memory or tribute; a deleted tribute frees its person,
so Create tribute writes it again from the start.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | Delete sits on the memory card, under Retell, on the Memories and Tributes grids. | Retell, the other action on the memory, lives there. |
| D2 | The request names the memory by its stored id; anything not the owner's memory is a 404. | `memory-<index>` keys are positions: a stale page would hit another memory. |
| D3 | One transaction deletes the `memory_fts` row and the `groups` row; the child tables cascade. | Every child table cascades; audio files go at the next film build. |
| D4 | Delete is disabled and refused while Rebuild memories or a Retell runs. | A retelling writes to its memory by id; Retell follows the same rule. |
| D5 | A film being made or waiting for the deleted memory is cancelled; another memory's film is moved to its new key. | A waiting film is stored by key and resolved again when it starts. |
| D6 | One tribute per person stays. | Delete then Create is the way to write a tribute again. |
| D7 | A deleted event or theme memory may come back on the next Rebuild memories. | A rebuild composes them all again; no deletion is remembered. |
| D8 | The form posts through htmx and the answer reloads the page (`HX-Refresh`); without JavaScript, a redirect to the grid. | The grid keeps its scroll, and every card gets its new key. |
| D9 | A memory id is never reused: a delete trigger keeps the highest deleted id in `groups_id_floor`, and a new memory takes an id above it and above every live one. | `groups.id` has no AUTOINCREMENT, so a new tribute took the deleted one's id and a stale page could delete it. Rebuilding the table would cascade away its films and notes. |

## 3. Steps

1. **Store** — `albums/memory_store.py:delete_memory`; `db/schema.sql`: `groups_id_floor`
   and its trigger; memory inserts take a new id above it.
2. **Route** — `web/app.py`: `POST /organize/memories/{group_id}/delete`, the refusal,
   the film cancel and re-key, the reply.
3. **Card** — `web/templates/_album_card.html`: the Delete form with `hx-confirm`.
4. **Russian UI** — `i18n/ru.json`.

## 4. Tests

`tests/test_memory_delete_qa.py`, `tests/test_web_memory_delete_qa.py`,
`tests/i18n_qa/test_memory_delete_ru_qa.py`, `tests/test_design_docs_memory_delete_qa.py`.
The confirmation and the kept scroll are checked by hand on the live app.
