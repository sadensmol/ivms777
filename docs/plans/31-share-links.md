# PLAN 31 — TECH-65 (TECH-60): share a memory or album with a private link

- **Issue:** TECH-60 — https://linear.app/sadensmol/issue/TECH-60
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §3.2 (private share links), §6 (`share_links` /
  `share_link_photos`), §13 (`/shares`, `/s/<token>`), §13.1 (the shared grid and its leaf);
  `docs/ui.md` `/shares`, `/s/<token>`.

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A memory film could only leave the app as a downloaded file. The owner can now make a
secret, read-only link to one memory or one album, with an optional expiry, and revoke
it. A viewer opens it with no account and sees only that memory's film and photos, or
that album's photos.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | A **Share…** block on every Organize card; the active links on `/shares`, opened from **Shared links** in the Organize head. | The card is where the owner sees the album; an answer in place keeps the grid's scroll. The nav keeps its six destinations. |
| D2 | A memory link follows the stored memory and is deleted with it (`ON DELETE CASCADE`). | The film is stored per memory group. A full rebuild deletes the groups, and their ids can be reused. |
| D3 | An album link stores a snapshot: title, description and photo list. | Date, camera and place albums are computed on each view; camera and place keys are list positions. |
| D4 | One option, **Show people's names**, off by default. Paths, GPS and EXIF are never shown. | The story pass speaks people's names, and speech cannot be edited, so a film that names a person is not offered with names off. Previews carry no EXIF. |
| D5 | Token: `secrets.token_urlsafe(32)`, stored as it is. One 404 for every refusal. `no-store`, `Referrer-Policy: same-origin`, `noindex` on every `/s/` answer. | A database reader already holds every photo. One 404 tells a guesser nothing. A revoked photo does not come back from the browser cache. The token never leaves the origin, and the leaf reads its same-origin referrer to close with `history.back()`. |
| D6 | Revoke deletes the row. Expiry is a date, valid through its end in UTC. Time comes from `app.state.clock`. | One rule on every profile; tests move the clock. |
| D7 | `feed-gl.js` reads its timeline URL and image prefix from `data-timeline` / `data-img`, with the owner's URLs as the default. | One player for both pages. |
| D8 | No schema version step. | The schema script creates missing tables on every start. |

## 3. Steps

1. Docs: design §3.2, §6, §13, §13.1; `docs/data-model.md`; `docs/ui.md`.
2. `db/schema.sql`: `share_links`, `share_link_photos`.
3. `albums/share_links.py`: create, find, list and revoke links; the photo list; the
   people-name check.
4. `web/share_api.py`: `POST /shares`, `GET /shares`, `POST /shares/{id}/revoke`, and the
   viewer routes under `/s/{token}`; templates `shares.html`, `_share_rows.html`,
   `_share_created.html`, `share.html`, `share_photo.html`; `share.css`, `share.js`.
5. `_album_card.html` (the Share block), `organize.html` (the **Shared links** link and the
   refusal line).
6. `feed-gl.js`: the two `data-` attributes.
7. `i18n/ru.json`: every new text.

## 4. Tests

`tests/test_share_links_qa.py`, `tests/test_share_privacy_qa.py`,
`tests/test_design_docs_share_qa.py`, `tests/i18n_qa/test_share_ru_qa.py`.
