# PLAN 30 — TECH-40: a faces layer on every photo

- **Issue:** TECH-40 — https://linear.app/sadensmol/issue/TECH-40
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §6 (`face_groups` / `faces`), §13 (`/photo/{id}`), §13.1
  (rules 1 and 4); `docs/ui.md` `/photo/{id}`.
- **Builds on:** plan 27 (faces stage and grouping) and plan 28 (people own face groups).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

The photo page named the people it knew in a plain line, but it did not show where
each face was. It also gave no way to name a face. The photo page now has a faces
layer over the image. A **Faces (N)** button shows and hides one box per face. A known
face shows its person's name. An unknown face offers **Add to person**: attach it to an
existing person, or create a new one.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | Naming a face attaches its whole face group to the person. A face with no group first gets a group of its own. | The group is the unit of naming (§6). A face that joins a named group is that person at once (§8). A one-face group is hidden from "Faces to name", so the photo page is the first place to name it. |
| D2 | The layer is a fragment, `GET /photo/{id}/faces`, fetched after first paint. | The similar strip already loads this way. The photo page keeps naming each person once, in the People line. |
| D3 | The boxes are shown by default. The show/hide choice is kept in the browser's local storage (`ivms777.facesLayer`). | The issue asks to show the faces when a photo opens. Prev/next is a full page load, and the user's choice must survive it. |
| D4 | The memory film (`/feed/{key}`) gets no layer. | Every grid, memories included, opens the one `/photo/{id}` page. The film is a player, never a photo leaf (§13.1). |
| D5 | An open Add to person form is a level of the photo leaf. Esc closes it first. ← and → do not page while a form field has focus. | §13.1 rule 4: a leaf may hold levels of its own, and Esc unwinds them first. |
| D6 | No mermaid block changes. | No new service, flow or writer. The `app` node of §5 already names face groups. |

## 3. Steps

1. Docs: §6, §13 `/photo/{id}`, §13.1 rules 1 and 4, `docs/ui.md` `/photo/{id}`, this
   snapshot.
2. `ingest/people.py`: `PhotoFace`, `photo_faces`, `assign_face`,
   `create_person_for_face`.
3. `web/faces_api.py`: `GET /photo/{photo_id}/faces`,
   `POST /photo/{photo_id}/faces/{face_id}/assign` and `.../person`.
4. `web/templates/_photo_faces.html` (the layer and the People line);
   `web/templates/photo.html` (a frame around the image, the layer slot, the People
   line id, the script, the key handler); `web/static/app.css`.
5. `web/static/photo-faces.js`: load and swap the layer, show and hide, the form,
   `window.photoFaces.escape()`.

## 4. Acceptance criteria

AC1–AC12 of the TECH-40 run plan. The QA tests are `tests/test_web_photo_faces.py`,
`tests/test_people_photo_faces.py`, `tests/test_photo_faces_js.py` and
`tests/test_design_docs_photo_faces.py`.
