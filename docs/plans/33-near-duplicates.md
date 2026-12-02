# TECH-73 — Near-duplicate photos: group them in the library, keep them out of memories and films, remove them by hand

Status: draft · Stage: PLAN · Mode: single · Updated: 2026-12-02

## Problem

The library merges only byte-identical copies. Two shots that look almost the same are two separate photos. The issue's example is two frames of the same burst with a small change in pose. Both show in the library grid. Both can go into a memory and into its film, so the film shows the same moment twice.

The owner wants three things:

- The library shows one photo per group of near-duplicates. That photo carries a mark that says how many near-duplicates it hides.
- Memory building and film building use only that one main photo.
- Buttons remove near-duplicates from the library by hand.

**Evidence:** the issue text and its attached image (two burst frames, side by side). The design already names the gap: "Visually similar but not identical shots are near-duplicates and are handled by perceptual hashing" (design §6.1). No code does this, and the `photos.phash` column is never written (plan 24).

## Scope and acceptance

**Included**
- A perceptual hash for every photo, also for photos already in the library. No model computes it.
- A fixed near-duplicate rule, and one main photo for each group.
- The library grid, its search and its photo-page paging show only main photos. A badge on the main photo gives the number of hidden near-duplicates.
- A **Duplicates** section on the photo page. It lists the group, marks the main photo, gives a likeness % and has the Remove buttons.
- Remove from the library through an outbox and the worker, like folder deletion (§3.2c). The file on disk is never touched.
- Memory building (Rebuild, Retell, tributes) and film building use main photos only.
- `docs/design.md`, its mermaid diagrams and `docs/data-model.md` describe the new behaviour.

**Excluded**
- The filter counts in the library sidebar (facets, people, tags) still count every photo. See [D7](#decisions).
- The similar strip, chat retrieval, the Organize date, camera and place albums, and the stage-2 plan.
- A "not a duplicate" override, and choosing the main photo by hand. Removing the main photo makes another photo the main.
- Deleting anything from the user's disk.
- Marking memories as stale when the groups change.

**Acceptance**
1. [ ] **AC1** — Every photo that has a thumbnail gets a 64-bit perceptual hash, stored as 16 hex characters in `photos.phash`. Photos already in the library get it on the next worker pass. No model is called.
2. [ ] **AC2** — Two photos are near-duplicates only when both are true: (a) their hashes differ in at most 10 of 64 bits; (b) when both photos have an image embedding, the cosine of the two embeddings is at least 0.90. The two frames of the attached image are near-duplicates. A photo and a different photo with the same colours are not. Two photos with close hashes but an image cosine below 0.90 are not.
3. [ ] **AC3** — Each group has one main photo: the most pixels, then the most bytes, then the lowest id. Every other member is a near-duplicate of the main photo itself, so no chains form. A photo is in one group at most. The groups are computed again after a hash is added, an embedding is added or removed, or a photo is removed.
4. [ ] **AC4** — The library grid shows only main photos and photos that are in no group. This is true for every sort, filter and search, for the infinite-scroll pages, and for prev/next on a photo opened from the library. A main photo's tile has a badge that shows N, the number of hidden near-duplicates. Other tiles have no such badge. The existing `×N` badge for exact copies does not change.
5. [ ] **AC5** — The photo page of any group member has a **Duplicates** section. It shows every photo of the group with a thumbnail, marks the main photo, shows each photo's likeness % to the main photo, and has a **Remove from library** button for each photo. It also has one **Remove all duplicates** button, which keeps the main photo. A thumbnail opens that photo with `ctx=duplicates:<id>`, under the §13.1 rules: `location.replace`, and close goes to the origin photo first, then to the grid.
6. [ ] **AC6** — Remove asks for confirmation. It records a removal request and redraws the section in place, with no history push. The removed photo shows "Removing…". The worker then deletes the photo, its metadata and its stored files, as folder deletion does, and computes the groups again. The source file on disk stays. The server refuses, with a reason and no write, a removal of a photo that is in no group, a photo of another owner, or a photo whose removal would leave the group with no photo that stays.
7. [ ] **AC7** — Rebuild memories, Retell of a memory, tribute photo selection and the tribute picker's photo count use only main photos and photos in no group.
8. [ ] **AC8** — A film build uses only main photos. A memory built before this change that holds a near-duplicate makes a film without that photo.
9. [ ] **AC9** — `docs/design.md` (§6, §6.1, §8, §11 and its mermaid diagram, §11.1, §13, §13.1) and `docs/data-model.md` describe this behaviour. `make test` and `make lint` pass.

## Open questions

none

## Proposed solution and decisions

**How two photos are found alike.** The worker hashes each photo's detail thumbnail with a perceptual hash. This is a 64-bit fingerprint of the picture's coarse light-and-dark layout. Two photos whose fingerprints differ in few bits look the same. It needs only Pillow and numpy, which the worker already has, so no model is loaded ([D1](#decisions)). The hash can also match two different pictures that are both dark or plain, such as night frames or sky. So when both photos already have their SigLIP image vector (the `embed` stage), a second check asks that the two vectors also agree ([D2](#decisions)). On the attached pair the hash differs in 2 of 63 bits. A mirrored copy of the same frame, which has the same colours but a different picture, differs in 34 bits ([M1](#appendix)).

**How groups form.** The worker sorts the owner's photos by how good a main photo each one is ([D3](#decisions)). It walks that list. Each photo joins the first main photo it matches, or it becomes a main photo itself. Every member therefore matches its main photo directly. A long chain of "each looks like the next one" never pulls unrelated photos together. Each member stores its main photo's id in a new column, `photos.duplicate_of`, which is empty for a main photo ([D4](#decisions)). The pass runs again only when its inputs change ([D5](#decisions)).

**What the person sees.** The grid hides each member, and the main photo shows a `⧉ N` badge. The photo page lists the group with a likeness % (100 % minus the share of hash bits that differ) and the Remove buttons ([D6](#decisions)). A thumbnail in that list opens the photo one level under the library, like the similar strip does, with its own `ctx=duplicates:<id>`. Prev/next then page through the group ([D8](#decisions)).

**Removing.** Remove follows the folder-deletion pattern (§3.2c): the request writes an outbox row, and the worker deletes the photo with the same steps a folder deletion uses ([D9](#decisions)). Removing the main photo is allowed, and the next pass picks a new main photo. The server never lets every photo of a group go.

**Memories and films.** Photo selection for memories already happens in three places: the pool for Rebuild, the current photos for Retell, and the person's photos for a tribute. Each of them skips members. The film's photo list skips members too, which covers memories built before this change ([D10](#decisions)).

**Current decisions**
- [D1](#decisions) — Model: perceptual hash (DCT pHash, 64 bits) of the upright detail thumbnail, computed in the worker with Pillow and numpy. It is stored in the existing unused `photos.phash` column.
- [D2](#decisions) — Model: near-duplicate = Hamming distance ≤ 10 and, when both photos are embedded, image cosine ≥ 0.90. Both values are settings in `config.py`.
- [D3](#decisions) — Model: main photo = most pixels → most bytes → lowest id. Greedy grouping against main photos only.
- [D4](#decisions) — Model: a nullable `photos.duplicate_of` column (FK to `photos`, `ON DELETE SET NULL`) instead of `groups` rows.
- [D5](#decisions) — Model: grouping runs in drain group 1 (no model needed), guarded by a stored input signature.
- [D6](#decisions) — Model: the `⧉ N` badge with N = hidden members. The likeness % comes from the hash.
- [D7](#decisions) — Model: sidebar counts are left alone.
- [D8](#decisions) — Model: a new `ctx=duplicates:<id>` that mirrors `similar:<id>`.
- [D9](#decisions) — Model: a `photo_removals` outbox that reuses the folder-deletion photo cascade.
- [D10](#decisions) — Model: members are filtered where photos are picked, plus at the film's photo read.
- [D11](#decisions) — Model: the plan is also copied to `docs/plans/33-near-duplicates.md` (project convention).

**Risks**
- The 0.90 cosine bar is not measured on the owner's library ([M2](#appendix)). A bar that is too high only leaves some near-duplicates visible. That is the safe direction: no photo is hidden by mistake. Both values are settings.
- A narration draft (§11.3) stores a photo for each passage. If a draft's photo becomes a member, a retry of that draft must not crash. [S7](#s7-memories-tributes-and-films-use-main-photos-only) checks this case.
- Removing a photo deletes the stored original and every derived row, as folder deletion does. Uploading the same folder again brings the photo back.

## Implementation

### S1 — Write the design first

The design changes before the code, as the project `CLAUDE.md` requires. §6: the `phash`, `duplicate_of` and `photo_removals` shapes. §6.1: a new "Near-duplicates" part with the rule, the main-photo order, the badge, the Duplicates section and Remove. §8: hashing and grouping in drain group 1. §11: the pool and its mermaid "Owner's PROCESSED photos" node say "main photos only", and tributes say the same. §11.1: Signals reads main photos only. §13: the library badge and the photo-leaf Duplicates section. §13.1: `ctx=duplicates:<id>` in rules 2 and 4. Update `docs/data-model.md` with the DDL.

<details>
<summary>S1 details</summary>

- where: `docs/design.md` §6, §6.1, §8, §11 (mermaid), §11.1, §13, §13.1; `docs/data-model.md`
- needs: none
- check: [V11](#tests-to-add-or-extend); the existing `tests/test_design_docs_*` still pass

</details>

### S2 — Schema: the main-photo link and the removal outbox

Add `photos.duplicate_of INTEGER REFERENCES photos(id) ON DELETE SET NULL` with an index. Add the `photo_removals` outbox table. Existing databases gain both through the idempotent migration.

<details>
<summary>S2 details</summary>

- where: `db/schema.sql`; `db/connection.py:_ADDED_COLUMNS` (SQLite allows `ADD COLUMN … REFERENCES` with a NULL default); index `photos_duplicate_of_idx`
- table: `photo_removals(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, photo_id INTEGER NOT NULL UNIQUE REFERENCES photos(id) ON DELETE CASCADE, requested_at TEXT NOT NULL)`
- reuse checked: `folder_deletions` is keyed by folder name, so it cannot hold one photo. `voice_deletions` belongs to the voice domain.
- needs: none
- check: [V1](#tests-to-add-or-extend)

</details>

### S3 — Hash every photo

A new module computes the pHash of a Pillow image: grayscale, 32×32 Lanczos, a 2-D DCT-II with a numpy matrix, the top-left 8×8 block, and a bit for each value above the median of those 64 values. That gives 16 hex characters. A backfill in drain group 1 hashes each photo that has a thumbnail but no `phash`. It reads the detail thumbnail from derived storage. A broken thumbnail logs a warning and is skipped. The pass never fails because of it.

<details>
<summary>S3 details</summary>

- where: new `ingest/duplicates.py` → `perceptual_hash(image) -> str`, `hash_distance(a, b) -> int`, `backfill_phashes(conn, derived, detail_px) -> int`; called from `ingest/pipeline.py:drain_pass` group 1, after `backfill_thumbnails`
- needs: [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox)
- check: [V2](#tests-to-add-or-extend), [V3](#tests-to-add-or-extend)

</details>

### S4 — Group near-duplicates

`regroup_duplicates(conn, owner_id, rule)` reads the owner's hashed photos (id, phash, width, height, bytes) and their image vectors (`embedding/store.py:read_vectors`, only for hash-close pairs). It applies the [D2](#decisions) rule and the [D3](#decisions) greedy pass, then writes `duplicate_of` in one transaction. A signature of its inputs, stored in `app_settings`, skips the pass when nothing changed. The signature is the hashed count, the highest hashed id, the embedded count and the removed count. The pass runs in drain group 1 after [S3](#s3-hash-every-photo), and again after removals ([S5](#s5-remove-a-photo-from-the-library)).

<details>
<summary>S4 details</summary>

- where: `ingest/duplicates.py` → `DuplicateRule(phash_max: int, image_min: float)` (frozen dataclass), `regroup_duplicates(conn, owner_id, rule) -> bool`; `config.py` → `duplicate_phash_max: int = 10`, `duplicate_image_min: float = 0.90`, the same `Field(ge, le)` style as `similar_min_cosine`
- performance: numpy XOR + popcount over the main-photo array, one row at a time. This is O(N × mains) and takes under one second for 10 000 photos.
- needs: [S3](#s3-hash-every-photo)
- check: [V4](#tests-to-add-or-extend), [V5](#tests-to-add-or-extend)

</details>

### S5 — Remove a photo from the library

`request_photo_removal(conn, owner_id, photo_id)` writes the outbox row. It refuses (raises `PhotoRemovalRefused` with a reason) in three cases: the photo belongs to another owner, the photo is in no group, or the group would have no photo left that stays. `process_photo_removals` drains the outbox. It calls the folder-deletion photo cascade (`_delete_photo`), then prunes memories and face groups that became empty, and then regroups. It runs in drain group 1 next to `process_folder_deletions`.

<details>
<summary>S5 details</summary>

- where: `ingest/folders.py` → `request_photo_removal`, `process_photo_removals` (they share `_delete_photo`, `_prune_empty_memories` and `prune_empty_groups`; update the module docstring); `ingest/pipeline.py:drain_pass`
- needs: [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox), [S4](#s4-group-near-duplicates)
- check: [V6](#tests-to-add-or-extend)

</details>

### S6 — Library grid and photo page

Hide members in the library: `_filter_where` adds `p.duplicate_of IS NULL`, so `fetch_page`, `_search_page` and `_ordered_ids` all agree. Add the hidden count to `SELECT_COLS` and the `⧉ N` badge to `_grid_page.html`. The photo page reads the group (main photo first, then members by id). A new `_duplicates.html` fragment shows thumbnails, the main-photo mark, the likeness %, the Remove buttons (`hx-post`, `hx-confirm`, swap the section in place) and "Removing…" for photos with a pending removal. Add two endpoints, each answered with the fragment, or with 409 and the reason when refused: `POST /photo/{id}/duplicates/{member_id}/remove` and `POST /photo/{id}/duplicates/remove-all`. Add `ctx=duplicates:<id>` to `_photo_context` and `_origin_url`, mirroring `similar:<id>`. Translate every new string to Russian (§13.2).

<details>
<summary>S6 details</summary>

- where: `web/app.py` (`SELECT_COLS`, `_filter_where`, `photo_detail`, `_photo_context`, `_origin_url`, new routes), `web/templates/_grid_page.html`, `web/templates/photo.html`, new `web/templates/_duplicates.html`, `web/static/app.css`, the `i18n/` Russian catalog
- needs: [S4](#s4-group-near-duplicates), [S5](#s5-remove-a-photo-from-the-library)
- check: [V7](#tests-to-add-or-extend), [V8](#tests-to-add-or-extend), [V12](#tests-to-add-or-extend)

</details>

### S7 — Memories, tributes and films use main photos only

Add `duplicate_of IS NULL` to both `seed_candidates` queries and to `tribute_candidates` and `tribute_photos`. Filter members out of the current photos in `rebuild_memory` (Retell). Filter them out in `feed/signals.py:read_signals`. Check that a narration-draft retry whose passage photo is now a member still builds or fails with its reason, and never crashes.

<details>
<summary>S7 details</summary>

- where: `albums/seeds.py:seed_candidates`, `_undated_runs`; `albums/tribute.py:tribute_photos`, `tribute_candidates`; `albums/memories_build.py:rebuild_memory`; `feed/signals.py:read_signals`
- needs: [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox)
- check: [V9](#tests-to-add-or-extend), [V10](#tests-to-add-or-extend)

</details>

### S8 — Plan snapshot in the repo

Copy the final plan to `docs/plans/33-near-duplicates.md`. This is the project's plan convention.

<details>
<summary>S8 details</summary>

- where: `docs/plans/33-near-duplicates.md`
- needs: [S1](#s1-write-the-design-first)–[S7](#s7-memories-tributes-and-films-use-main-photos-only)
- check: the file exists and matches the final design

</details>

## Testing

### Tests to add or extend

The builder writes these tests. The owner tests the PR by hand ([V12](#tests-to-add-or-extend)).

| Id | Test | Add / extend | Type | Scenario → expected result | File / suite | Covers |
|---|---|---|---|---|---|---|
| V1 | migration adds the column and the outbox | add | unit | old-shape DB → `migrate` twice → `duplicate_of` and `photo_removals` exist; deleting a main photo sets its members' `duplicate_of` to NULL | `tests/test_duplicates.py` | AC3; [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox) |
| V2 | hash is stable and close for near-identical images | add | unit | a generated image vs. the same image re-encoded, slightly shifted and slightly brightened → distance ≤ 10; vs. mirrored and vs. a different pattern → distance > 10; 16 hex chars | `tests/test_duplicates.py` | AC1, AC2; [S3](#s3-hash-every-photo) |
| V3 | backfill hashes existing photos with no model | add | unit | photos with thumbnails and NULL `phash` → one pass → all hashed; a broken thumbnail is skipped and logged; no inference client is built | `tests/test_duplicates.py` | AC1; [S3](#s3-hash-every-photo) |
| V4 | grouping rule and main-photo order | add | unit | close hashes, no vectors → one group, main = more pixels; close hashes + cosine 0.85 → no group; chain A~B, B~C, A≁C → C is not in A's group | `tests/test_duplicates.py` | AC2, AC3; [S4](#s4-group-near-duplicates) |
| V5 | regroup signature | add | unit | second pass with no change → returns False and writes nothing; a new embedding → regroups | `tests/test_duplicates.py` | AC3; [S4](#s4-group-near-duplicates) |
| V6 | removal outbox | add | unit | request → row; drain → photo, vec, fts, thumbnails and original gone, memory pruned, group regrouped; refused for: no group, other owner, last photo that stays | `tests/test_photo_removal.py` | AC6; [S5](#s5-remove-a-photo-from-the-library) |
| V7 | library hides members and shows the badge | add | integration (TestClient) | group of 3 → `/library` and `/library/page` show the main photo with `⧉ 2`; members are absent from search and from prev/next of `ctx=library` | `tests/test_web_duplicates.py` | AC4; [S6](#s6-library-grid-and-photo-page) |
| V8 | Duplicates section and Remove endpoints | add | integration | `/photo/{member}` lists the group and the main-photo mark; POST remove → fragment with "Removing…"; remove-all → every member except the main photo is queued; refusal → 409 and reason; `ctx=duplicates:<id>` close URL = the origin photo | `tests/test_web_duplicates.py` | AC5, AC6; [S6](#s6-library-grid-and-photo-page) |
| V9 | memories and tributes skip members | add | unit | `seed_candidates`, `tribute_photos`, `tribute_candidates` and Retell candidates exclude members | `tests/test_memory_duplicates.py` | AC7; [S7](#s7-memories-tributes-and-films-use-main-photos-only) |
| V10 | film skips members | add | unit | memory holding a member → `read_signals` returns main photos only | `tests/test_memory_duplicates.py` | AC8; [S7](#s7-memories-tributes-and-films-use-main-photos-only) |
| V11 | design text | add | doc check | design §6.1 names the rule, the main-photo order and Remove; §13.1 names `ctx=duplicates:<id>` | `tests/test_design_docs_duplicates.py` | AC9; [S1](#s1-write-the-design-first) |
| V12 | owner's hand test | — | manual | upload the two burst frames → one tile with `⧉ 1`; open it → Duplicates section; Remove one → it goes after the worker pass; Rebuild memories → a memory has no duplicate frame | live UI (owner only) | AC4–AC8 |

### Existing regression tests to run

| Id | Behaviour to preserve | Existing test / suite | Why run it |
|---|---|---|---|
| V13 | folder deletion cascade | `tests/test_folder_deletion.py` | [S5](#s5-remove-a-photo-from-the-library) reuses its photo cascade |
| V14 | library grid, filters, photo leaf navigation | `tests/test_web_photo.py`, `tests/test_date_filter.py`, `tests/i18n_qa/test_library_ru.py` | [S6](#s6-library-grid-and-photo-page) changes the grid query |
| V15 | memory seeds, build, tributes, film signals | `tests/test_memory_seeds.py`, `tests/test_memories_build.py`, `tests/test_tribute_*`, `tests/test_feed_signals.py`, `tests/test_feed_build.py` | [S7](#s7-memories-tributes-and-films-use-main-photos-only) filters photo selection |

<details>
<summary>Test commands and setup</summary>

- Targeted: `uv run pytest -q tests/test_duplicates.py tests/test_photo_removal.py tests/test_web_duplicates.py tests/test_memory_duplicates.py tests/test_design_docs_duplicates.py`
- At finish: `make test` (`uv run pytest -q`) and `make lint` (`uv run ruff check .`)
- Never against the running stack (project `CLAUDE.md`): no requests to the app or the models service

</details>

## Documentation

- `docs/design.md` — §6, §6.1, §8, §11 (mermaid), §11.1, §13 and §13.1, as in [S1](#s1-write-the-design-first).
- `docs/data-model.md` — the `photos.duplicate_of` column, the `phash` comment and the `photo_removals` DDL.
- `docs/ingest-pipeline.md` and `docs/ui.md` — a line each for the group-1 hashing pass and the Duplicates section, if they list the passes or the leaf sections.

## Appendix

<details>
<summary>Sources and measurements</summary>

### Sources

| Source | Link / path | Evidence it provides |
|---|---|---|
| Issue | `run/issue.md` | grouping, the badge, no near-duplicates in memories and films, manual remove buttons, "strong mechanism … by some coefficient" |
| Attachment | `run/attachments/1-image.png` | two burst frames with a small change in pose |
| Project rules | `ivms777/CLAUDE.md` | design first, one model process, outbox deletion, never touch source folders, §13.1 navigation, verify by tests |
| Design | `docs/design.md` §6, §6.1, §8, §9, §11, §11.1, §13, §13.1 | "near-duplicates … handled by perceptual hashing"; burst = 90 s + cosine 0.80; navigation rules |
| Retrieval doc | `docs/retrieval.md` → Similar-photo scoring | image cosine: random pair 0.558, STRICT 0.80 = top 4 % of pairs |
| Schema | `db/schema.sql:28` | `photos.phash TEXT` exists |
| Plan 24 | `docs/plans/24-memory-movie.md:19` | `photos.phash` is never written |
| Grid | `web/app.py:170-185`, `:445-458`, `:494-505`, `:1768-1958` | `SELECT_COLS`, `_filter_where`, `fetch_page`, `_ordered_ids`, `_photo_context`, `_origin_url` |
| Deletion | `ingest/folders.py:51-145` | the outbox drain and the photo cascade |
| Pipeline | `ingest/pipeline.py:48-80` | drain group 1 (no model) |
| Memories | `albums/seeds.py:59-125`, `albums/compose.py:92-150`, `albums/memories_build.py:67-125`, `albums/tribute.py:50-99` | membership comes only from the candidate photos |
| Film | `feed/signals.py:148-175` | the film reads its photos from `group_photos` |

### Measurements

| Id | What | Tool / source | Environment and time window | Command / query | Result | Meaning |
|---|---|---|---|---|---|---|
| M1 | hash distance of the attached burst pair | Pillow + numpy script (DCT pHash, dHash, aHash) | scratch env, 2026-12-02 | crop both frames of `1-image.png`, hash, Hamming | pHash 2/63, dHash 2/64, aHash 0/64; mirrored control: pHash 34, dHash 32; grayscale 64×64 correlation 0.962 vs. 0.408 mirrored | the pair is far inside ≤ 10; a picture with the same colours lands at random-pair distance (≈32) |
| M2 | SigLIP cosine of the attached pair | — | — | — | not measured: project `CLAUDE.md` forbids loading a model, and no work was sent to the owner's running models service | the 0.90 bar rests on the documented distribution (random 0.558, top 4 % = 0.80) |
| M3 | owner library distribution | — | — | — | not measured: no library database exists on this host (only empty test databases under `/tmp`) | thresholds are settings and can be tuned |

</details>

<details>
<summary>Alternatives and supporting analysis</summary>

### Options

| Option | Advantages | Drawbacks | Verdict |
|---|---|---|---|
| pHash + image-cosine check | no model; works right after upload; the cosine removes false matches on dark or plain frames | two values to tune | chosen — [D1](#decisions), [D2](#decisions) |
| pHash only | simplest | dark, sky and plain photos collide | rejected |
| SigLIP cosine only (for example ≥ 0.95) | reads content | nothing until the `embed` stage runs; same-scene shots with a new framing score high | rejected |
| The director's burst rule (90 s + cosine 0.80) | already exists | too loose for hiding photos: it joins different framings at one spot; needs EXIF time | rejected |
| `groups(kind='duplicates')` rows | reuses a table | needs name and status values that mean nothing here; a photo is in one group at most, so a column fits | rejected — [D4](#decisions) |
| Connected components (union of all matching pairs) | catches longer bursts | chains join photos that do not look alike | rejected — [D3](#decisions) |

</details>

### Q&A

<details>
<summary>Q&A history</summary>

none yet

</details>

### Decisions

<details>
<summary>Decision history</summary>

#### D1 — Perceptual hash as the base signal (2026-12-02, PLAN, builder)

- decided: I decided to detect near-duplicates with a 64-bit DCT perceptual hash of the upright detail thumbnail, computed in the worker with Pillow and numpy and stored in the unused `photos.phash` column.
- done: Wrote [S3](#s3-hash-every-photo) and AC1; no implementation yet.
- why: design §6.1 already names perceptual hashing; `db/schema.sql:28` has the column; project `CLAUDE.md` forbids any model outside the models service, and a hash needs none; [M1](#appendix) puts the attached pair at 2 bits.
- rejected: SigLIP cosine alone (available only after `embed`).
- where: [S3](#s3-hash-every-photo), AC1

#### D2 — Rule and thresholds (2026-12-02, PLAN, builder)

- decided: I decided that a pair is a near-duplicate when the Hamming distance is ≤ 10 of 64 and, when both photos have image vectors, the cosine is ≥ 0.90. Both values are `config.py` settings.
- done: Wrote AC2 and [S4](#s4-group-near-duplicates); no implementation yet.
- why: [M1](#appendix): the burst pair is at 2, a different picture is at ≈32 (random level), and ≤ 10 leaves room for re-encoding, resizing and small motion. The cosine bar sits well above the similar-strip bar 0.80 (top 4 %, `docs/retrieval.md`), so it confirms the same scene and removes hash collisions on dark or plain frames. A strict bar fails safe: a missed pair stays visible.
- rejected: a burst rule with time windows (needs EXIF; copies with stripped EXIF are missed).
- where: AC2, [S4](#s4-group-near-duplicates)

#### D3 — Main photo and greedy grouping (2026-12-02, PLAN, builder)

- decided: I decided that the main photo is the one with the most pixels, then the most bytes, then the lowest id, and that photos join the first main photo they match, in that order.
- done: Wrote AC3 and [S4](#s4-group-near-duplicates); no implementation yet.
- why: the largest, richest file is the best one to keep; every member matches its main photo directly, so chains cannot form; the order is deterministic.
- rejected: connected components; choosing the main photo by quality tags (model output, can be absent).
- where: AC3, [S4](#s4-group-near-duplicates)

#### D4 — Store the group as `photos.duplicate_of` (2026-12-02, PLAN, builder)

- decided: I decided to add a nullable `duplicate_of` column (FK `photos.id`, `ON DELETE SET NULL`, indexed) instead of `groups` rows.
- done: Wrote [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox); no implementation yet.
- why: a photo is in one near-duplicate group at most; `groups` needs name and status values that mean nothing here; `SET NULL` brings members back into view at once if their main photo is deleted.
- rejected: `groups(kind='duplicates')`.
- where: [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox), [S4](#s4-group-near-duplicates), [S6](#s6-library-grid-and-photo-page), [S7](#s7-memories-tributes-and-films-use-main-photos-only)

#### D5 — When grouping runs (2026-12-02, PLAN, builder)

- decided: I decided to hash and group in drain group 1, and to skip the grouping when a stored input signature has not changed.
- done: Wrote [S3](#s3-hash-every-photo) and [S4](#s4-group-near-duplicates); no implementation yet.
- why: group 1 needs no model (`ingest/pipeline.py:48-80`); the worker owns writes (§5); the signature keeps a pass with no changes cheap.
- where: [S3](#s3-hash-every-photo), [S4](#s4-group-near-duplicates)

#### D6 — Badge and likeness (2026-12-02, PLAN, builder)

- decided: I decided to show `⧉ N` on the main photo's tile, with N = hidden members, and a likeness % = 100 × (1 − distance / 64) in the Duplicates section.
- done: Wrote AC4, AC5 and [S6](#s6-library-grid-and-photo-page); no implementation yet.
- why: the issue asks for "some link/icon that it has N similar photos" and "some coefficient"; `×N` is already used for exact copies.
- where: AC4, AC5, [S6](#s6-library-grid-and-photo-page)

#### D7 — Sidebar counts stay as they are (2026-12-02, PLAN, builder)

- decided: I decided not to change the facet, people and tag counts in the library sidebar.
- done: Listed under Excluded.
- why: the issue asks only for grouping in the grid; the counts are three separate queries; a count that includes hidden members is still true for the library.
- where: Scope → Excluded

#### D8 — `ctx=duplicates:<id>` (2026-12-02, PLAN, builder)

- decided: I decided to add a `duplicates:<id>` ctx that behaves like `similar:<id>` (grid = library, origin photo one level up, `location.replace`) and pages within the group.
- done: Wrote AC5 and [S6](#s6-library-grid-and-photo-page); no implementation yet.
- why: §13.1 requires a `ctx` for every drill-down. Reusing `similar:<id>` would page within the similar strip, which may not hold the member.
- rejected: reusing `similar:<id>`; thumbnails with no link.
- where: AC5, [S1](#s1-write-the-design-first), [S6](#s6-library-grid-and-photo-page)

#### D9 — Removal through an outbox (2026-12-02, PLAN, builder)

- decided: I decided to remove photos through a new `photo_removals` outbox that the worker drains with the folder-deletion photo cascade. The server refuses a removal that would leave a group with no photo that stays.
- done: Wrote AC6, [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox) and [S5](#s5-remove-a-photo-from-the-library); no implementation yet.
- why: project `CLAUDE.md` requires deletion through an outbox and a worker, and forbids touching source folders. The issue asks for manual remove buttons. The guard stops the group from being lost by mistake.
- where: AC6, [S2](#s2-schema-the-main-photo-link-and-the-removal-outbox), [S5](#s5-remove-a-photo-from-the-library), [S6](#s6-library-grid-and-photo-page)

#### D10 — Where memories and films skip members (2026-12-02, PLAN, builder)

- decided: I decided to filter members in `seed_candidates`, the Retell candidates, `tribute_photos` and `tribute_candidates`, and in the film's `read_signals`.
- done: Wrote AC7, AC8 and [S7](#s7-memories-tributes-and-films-use-main-photos-only); no implementation yet.
- why: memory membership comes only from the candidate photos (`albums/compose.py:127-128`); the film reads `group_photos`, so a filter there also covers memories built before this change.
- where: AC7, AC8, [S7](#s7-memories-tributes-and-films-use-main-photos-only)

#### D11 — Plan copy in `docs/plans/` (2026-12-02, PLAN, builder)

- decided: I decided to add `docs/plans/33-near-duplicates.md` as the project's plan snapshot. The run plan stays at the run base and is not committed.
- done: Wrote [S8](#s8-plan-snapshot-in-the-repo); no implementation yet.
- why: project `CLAUDE.md` says every plan lives in `docs/plans/NN-*.md`; the last one is `32-tributes.md`.
- where: [S8](#s8-plan-snapshot-in-the-repo)

</details>
