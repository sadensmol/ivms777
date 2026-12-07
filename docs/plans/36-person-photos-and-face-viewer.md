# PLAN 36 — TECH-90: the person page opens its photos, and one face viewer for faces

- **Issue:** TECH-90 — https://linear.app/sadensmol/issue/TECH-90
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §6 (`faces.dismissed`), §13 (`/photo/{id}`, `/people/{id}`,
  the face viewer, `/faces/{id}`), §13.1 (rule 1 People, rule 2 `ctx=person:<id>`, rule 4
  the face viewer as a level of the leaf).
- **Builds on:** plan 28 (people), plan 30 (photo faces layer).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

Two bugs on the person page. Its photo thumbnails were plain images: the owner could not
open a photo and step through this person's photos. Its faces showed four crops per group
and one group-wide action: the owner could not go through the faces one by one and unlink
or delete a wrong one. Now a photo opens the general photo viewer in the person's
collection, and one shared face viewer steps through faces and links, unlinks or deletes
the face shown.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | A person photo opens `/photo/<p>?ctx=person:<id>` with a push; close runs `history.back()` to the person page, `/people/<id>` as the fallback. | The owner asked for the general photo viewer over this person's photos; a replace would drop the person page from history and its own close would lose the People grid. |
| D2 | One face viewer — a dialog from `_face_viewer.html`, driven by `face-viewer.js` — on the person page and the face-group page. It is leaf state: no history, Esc closes it first. | The owner asked for a single shared mechanism; a page per face would be a leaf inside a leaf. |
| D3 | Delete face sets `faces.dismissed = 1` and clears the group; the row stays. | A new scan keeps a found-again row, so the face stays hidden; deleting the row would let the next scan insert it again. |
| D4 | Link moves only the face shown, pinned, into the target person's largest group (lowest id on a tie), or a new group of theirs; a face alone in its group attaches its group. | Attach on a group moves every face of it, which is wrong when one face is wrong; one main group per person keeps grouping steady. |
| D5 | The person collection shows no collage. | The person page already shows every photo, and a person can hold hundreds. |
| D6 | The photo faces layer is not changed; a deleted face simply leaves it. | Not asked. |

## 3. Steps

1. **Docs** — design §6, §13, §13.1, `docs/ui.md`, `docs/data-model.md`.
2. **Data** — `faces.dismissed` (schema + `_ADDED_COLUMNS`); `ingest/people.py:link_face`,
   `dismiss_face`; `photo_faces`, `_face_group_on_photo`, `release_face` skip a hidden face.
3. **Routes** — `POST /faces/face/{face_id}/link` (form `person_id`) and
   `POST /faces/face/{face_id}/delete`, 204 or 404 with the reason; release refuses a
   hidden face.
4. **Viewer** — `web/templates/_face_viewer.html` (host, hidden face list, dialog with
   Link / Not this person / Delete face) and `web/static/face-viewer.js` (open, step, act,
   refresh the page part, keep the place, close when empty).
5. **Pages** — the person page lists every face for the viewer, its crops open it, and
   **Go through faces (N)** opens it at the first face; the face-group page's crops open
   it; `faces.js` closes the page when its group is gone.
6. **Photo viewer** — `web/app.py:_photo_context` resolves `person:<id>`,
   `_origin_url` answers `/people/<id>`; the person page's thumbnails link to it.

## 4. Tests

- `tests/people_viewer_qa/` — the person collection (AC1–AC5), Link / Not this person /
  Delete face and their owner scope (AC9–AC11, AC13), the pages and the Russian texts
  (AC6, AC7, AC14), the docs (AC15).
- Stepping, keys, refresh in place and Esc run in the browser: the owner's manual check.
