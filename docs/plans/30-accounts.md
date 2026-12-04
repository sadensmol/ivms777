# PLAN 30 — TECH-43: accounts (login / create account) and update notices

- **Issue:** TECH-43 — https://linear.app/sadensmol/issue/TECH-43
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2, §3.2, §3.2c, §4.1, §5, §6, §13; `docs/data-model.md`;
  `docs/ui.md` (Accounts and the update notice, Settings popup).

This plan is a snapshot of one unit of work. The design is the current state.

## Problem

The app has no accounts today. It serves one implicit owner: every query uses the same
fixed owner number from the config, and anyone who reaches the URL sees the whole library.
The design lists login and signup as deferred work.

The owner wants:

- a login page and a create-account page, with a simple login and password, kept in the
  existing SQLite database;
- each account with its own content and settings: upload folders, photos, people, faces,
  voices, memories, films, chat and per-account settings;
- models shared by the whole app, not chosen per account;
- a notice on every open page when the device restarts or a new version is deployed, so
  people do not lose their work.

**Evidence:** the issue text (run/issue.md); "There is no auth, no login, no user table"
(ivms777/docs/design.md §3.2); the owner number is one config constant
(ivms777/config.py:134) that 85+ product call sites read.

## Scope and acceptance

**Included**
- Create account, log in, log out. Every app page and API needs a logged-in session.
- Each request works on the logged-in account's data only.
- The library already on the device stays whole and goes to the first account.
- Model choices are app-wide. A model switch reprocesses the photos of every account.
- Long jobs (film prepare, memories build) of one account never show up for another
  account, and another account cannot cancel them.
- An update notice on every open page: before a redeploy, while the app is down, and
  after it is back.
- An upload that is in progress when the app restarts resumes by itself.

**Excluded**
- Password change or reset, account deletion, an admin role, quotas, login rate limits.
- HTTPS. The app stays on plain HTTP on the LAN (design §3.2b).
- Automatic restart of a film or memories build that a restart stopped. The film page
  already says "interrupted — prepare it again" (ivms777/web/app.py:1202).
- Separate storage folders per account on disk (see D1).

**Acceptance**
- **AC1** — A visitor with no session who opens any app page (for example
  `/library?q=beach`) gets the login page. After login, they land on that same page with
  the same query.
- **AC2** — On the create-account page, a new login and a password of at least 8
  characters create the account and log the person in. A login that is already taken
  (case-blind) or a short password is refused with a message, and no account is created.
- **AC3** — A wrong password or an unknown login is refused with one message that does
  not tell which part was wrong. A correct pair logs in.
- **AC4** — Log out ends the session. The next page request gets the login page.
- **AC5** — A session survives an app restart: after a redeploy the person is still
  logged in.
- **AC6** — On a device that already holds a library, the first account created owns that
  library: photos, upload folders, people, faces, voices, memories, films, chat history
  and per-account settings. Nothing is lost or moved.
- **AC7** — Account B sees none of account A's photos, upload folders, people, face
  groups, voices, memories, films, chat history or per-account settings (film language,
  chat options). A direct link to an item of A (photo, thumbnail, original, person, voice,
  face group, memory, film) returns 404 for B.
- **AC8** — Account B uploads a photo that account A already has: B gets its own photo.
  B deletes that folder: the photo goes from B only. A's photo, its original and its
  thumbnails stay.
- **AC9** — Model choices are app-wide. A model one account chooses in the settings popup
  is the model that every account sees and uses. The switch queues the photos of every
  account again. The popup says that the choice applies to every account. The choice
  made before this change is kept.
- **AC10** — Account B never sees the progress of account A's film or memories build and
  cannot cancel it. A prepare by B while A's build runs waits, and starts when A's ends.
- **AC11** — Before a redeploy with `make run-jetson`, every open page shows a banner that
  a new version will be applied soon, and that work on the page is kept.
- **AC12** — While the app cannot be reached (restart or redeploy), every open page shows
  "Applying a new version — reconnecting…". The page does not reload, and typed text,
  filters and scroll position stay.
- **AC13** — When the app is back with a new version, the banner says so and offers a
  Reload button. The page never reloads by itself.
- **AC14** — An upload in progress during a restart holds the files that failed, sends
  them again when the app is back, and finishes with every file sent. The person does not
  pick the folder again.
- **AC15** — With `IVMS777_REQUIRE_LOGIN=false` the app works as it does today: no login,
  one owner.

## Open questions

none

## Proposed solution and decisions

**Accounts.** Two new tables hold accounts (login, password hash) and sessions. The login
page and the create-account page are the only pages open without a session. A gate in
front of every other route reads the session cookie and finds the account. A request with
no session gets the login page (pages) or 401 (API and HTMX calls). The login page keeps
the address the person asked for and returns them there, so the person does not lose
their place (CLAUDE.md "never lose the user's place").

**Per-account data.** Every table with personal data already has an owner column, and
every query already filters on it (design §3.2). The change replaces the fixed owner
number with the logged-in account in every route and in every background job. Data rows
are not changed. The first account takes the owner number that the existing library
already uses, so that library becomes the first account's library.

**Shared photo files.** The stored originals and thumbnails are named by their content, so
two accounts with the same photo share one file on disk. Deleting a folder today removes
that file without a check. The fix: the delete keeps the file while a photo of any account
still uses it. Voice files and film audio already have this check.

**App-wide models.** The model choices move from "the owner's settings" to "the app's
settings". The current choices move with them. A switch queues the photos of every
account again, because all accounts share one search index.

**Long jobs.** The device still runs one film and one memories build at a time. The
running job now records its account. Progress, Cancel and "your film is ready" show only
for that account. A job of another account waits in the queue. It never cancels the
running one.

**Update notices.** A new status call returns the running version and any planned
update. A small script on every page asks for it every few seconds:

- planned update → "A new version will be applied in about N seconds. Your work on this
  page is kept.";
- no answer → "Applying a new version — reconnecting…";
- a different version → "A new version is running" with a Reload button.

`make run-jetson` builds the images first, then posts the notice, waits 20 seconds, and
only then restarts the containers. Sessions live in the database, so nobody is logged out.

**Current decisions**
- D1 — Model: one shared file store. The owner column splits the data. Folder delete
  keeps a file another account still uses.
- D2 — Model: the first account created owns the existing library.
- D3 — Model: random session token in an HttpOnly cookie, its hash in the database,
  valid for 30 days.
- D4 — Model: passwords hashed with the standard-library scrypt. No new dependency.
- D5 — Model: anyone who reaches the app can create an account. There is no admin role,
  and any account can change the app-wide models.
- D6 — Model: app-wide settings stay in the existing settings table, under a reserved
  "app" scope.
- D7 — Model: a `require_login` setting, on by default. Off keeps today's single-owner
  mode, and the existing test suite runs in that mode.
- D8 — Model: long jobs are recorded per account. A job of another account queues and
  never cancels.
- D9 — Model: the update notice uses a status call, a notice stored in the database and
  a 20-second wait in `make run-jetson`. The page never reloads by itself.
- D10 — Model: upload.js sends a file again only after a network failure, never after a
  refusal from the server.
- D11 — Model: write the plan snapshot `docs/plans/30-accounts.md`, as the project rule
  asks.

**Risks shown here**
- **The first sign-up takes the library** (D2). After the update, anyone on the
  network who creates the first account gets the existing library. Mitigation: the
  create-account page says so while no account exists. The PR text tells the owner to
  create their account right after the deploy.
- **Open sign-up** (D5). Anyone who reaches the app can create an account. They see
  only their own empty library, but they can change the app-wide models. This follows the
  issue ("create account") and has no admin role.
- **A model switch is now app-wide work** (D6). One account's switch re-embeds every
  account's photos. The popup says this before the person confirms.

## Implementation

### S1 — Design doc first

Update the design before code, as the project rule asks. Change: non-goals (remove
"authentication, signup"), multi-tenancy (accounts, sessions, the first account takes the
library, the login switch), model slots (app-wide), the architecture diagram (login,
status poll, update notice), the data model (the two new tables, the app scope), folder
delete (a file shared with another account stays), and the UI (login and create-account
pages, account name and Log out in the nav, the update banner, upload resume). Write the
plan snapshot `docs/plans/30-accounts.md`.

- where: `ivms777/docs/design.md` §2, §3.2, §3.2c, §4.1, §5 (mermaid), §6, §13;
  `ivms777/docs/data-model.md`; `ivms777/docs/ui.md`; new `ivms777/docs/plans/30-accounts.md`
- needs: none
- check: the doc matches the code at the end of S10; mermaid block renders

### S2 — Accounts and sessions storage

Add the `accounts` table (id, login unique case-blind, password hash, created time) and the
`account_sessions` table (token hash, account, created time, expiry). Add the account
functions: create, verify a login and password, start a session, find a session, end a
session. Passwords use scrypt with a random salt per password. Login: 3–32 characters,
letters, digits, `.`, `_` and `-`. Password: at least 8 characters. Bump the schema
version. The migration also moves the stored model choices to the app scope (S6).

- where: `ivms777/db/schema.sql`; `ivms777/db/connection.py` (`SCHEMA_VERSION`,
  `_migrate_locked`); new package `ivms777/accounts/` (`passwords.py`, `store.py`)
- needs: none
- check: V1, V4

### S3 — Login gate and the login, create-account and log-out pages

A middleware reads the session cookie for each request. Open without a session: `/login`,
`/signup`, `/static/*`, `/api/status`. Other requests with no valid session: a page
request gets a redirect to `/login?next=<the asked path and query>`; an HTMX request gets
401 with `HX-Redirect`; an `/api/*` request gets 401 JSON. `next` must be a local path,
never another site. The request carries the account id for the routes. The nav shows the
login name and a Log out button. The create-account page says, while no account exists,
that the first account takes the library already on the device. A new setting
`require_login` (env `IVMS777_REQUIRE_LOGIN`, default true): when false, there is no gate
and every request is the config owner, as today.

- where: new `ivms777/web/accounts_api.py` (routes, middleware, owner dependency);
  `ivms777/web/app.py:create_app` (register it); new templates `login.html`,
  `signup.html`; `ivms777/web/templates/base.html` (nav); `ivms777/config.py`
  (`require_login`)
- needs: S2
- check: V2, V3

### S4 — Every route works on the logged-in account

Replace the fixed owner (`ctx.settings.owner_id`) with the request's account in every
route: library, photo, thumb, original, similar, upload, organize, memories, feed, notes,
chat, people, faces, voices. A background job started by a route takes the account when
it is started, not when it runs (voice tests, hearings, bakes, voice deletion wake-ups).
On start-up, the bake reattach uses the account stored in the bake's tag.

- where: `ivms777/web/app.py`, `ivms777/web/upload_api.py`, `ivms777/web/people_api.py`,
  `ivms777/web/faces_api.py`, `ivms777/web/voices_api.py` (`_is_app_bake`, the drain,
  test, hearing and bake runners, start-up reattach near line 619)
- needs: S3
- check: V5; full suite with `require_login=false` (V11)

### S5 — Worker drains for every account, and shared files survive a folder delete

The worker's folder-deletion and voice-deletion drains handle the rows of every account,
not only the config owner. The folder delete removes an original and its thumbnails only
when no photo of any account still has the same content.

- where: `ivms777/ingest/pipeline.py:drain_pass`; `ivms777/ingest/folders.py`
  (`process_folder_deletions`, `_delete_photo`); `ivms777/feed/saved_voices.py`
  (`process_voice_deletions`)
- needs: S2
- check: V6

### S6 — App-wide model choices

Read and write the model choices in the app scope (`APP_SCOPE = 0` in the settings
store). A switch and its preview count and queue the photos of every account. The
start-up repair of the vector width queues every account's photos. The settings popup
says that a change applies to every account. The migration moves the stored `model_slot.*`
rows of owner 1 to the app scope, once.

- where: `ivms777/db/settings.py`; `ivms777/models/slots.py` (`resolve_key`, `preview`,
  `switch`, `_photo_count`); `ivms777/ingest/jobs.py:reprocess`;
  `ivms777/web/deps.py:_heal_vector_width`; `ivms777/web/templates/_settings_models.html`
- needs: S2
- check: V7

### S7 — Long jobs belong to one account

The memories build and film prepare state records the account. The progress fragment,
Cancel and the "building" view check the account. A request from another account while a
job runs is queued (one waiting job per kind). The running job is never cancelled by
another account. Within one account, the current behaviour stays: a new prepare cancels
and replaces its own running film.

- where: `ivms777/web/app.py` (`memories_rebuild`, `memories_progress`, `_prepare`,
  `_start_film`, `feed_progress`, `feed_cancel`, the memory rebuild route near line 1390,
  the feed page near line 998)
- needs: S4
- check: V8

### S8 — Update notice

Add `GET /api/status`: `{"version": ..., "update_at": <time or null>}`. The version is
`IVMS777_VERSION` when it is set, else the process start time. Add the command
`python -m web.notice update --in <seconds>`: it stores the planned update time in the app
scope. The app clears it on start-up. A notice older than 5 minutes is ignored. Add
`web/static/status.js`, loaded by `base.html` and by the login pages. It asks every 3
seconds and shows the three banners. `make run-jetson`: build, post the notice (skipped
when the app is not running), wait 20 seconds, then `up -d`. The Makefile and compose pass
`IVMS777_VERSION` (short git commit).

- where: new `ivms777/web/notice.py`; `ivms777/web/app.py` (route, start-up clear); new
  `ivms777/web/static/status.js`; `ivms777/web/templates/base.html`;
  `ivms777/web/static/app.css`; `ivms777/Makefile:run-jetson`; `ivms777/compose.yaml`
- needs: S3
- check: V9, V10

### S9 — Upload resumes after a restart

When a file upload fails with a network error (no answer, not a refusal), upload.js keeps
that file, waits until `/api/status` answers again, and sends it again. The upload id
stays valid, because it is stored in the database. A refusal (4xx) is still reported as a
failed file.

- where: `ivms777/web/static/upload.js` (`sendOne`, `run`)
- needs: S8
- check: V10 (manual)

### S10 — Keep the existing suite meaningful

The shared `settings` test fixture sets `require_login=False`, so the existing tests keep
testing their features as the single owner. The existing tests that read or write the
model choices under owner 1 change to the app scope, because that behaviour changes on
purpose. No test is deleted or renamed.

- where: `ivms777/tests/conftest.py:settings`; `ivms777/tests/test_slots.py`,
  `test_slot_switch.py`, `test_web_settings.py`, `test_web_chat.py`,
  `test_pipeline_pass.py`, `test_fetch_models.py`, `test_app_settings.py` (only the
  model-choice lines)
- needs: S6
- check: V11

## Testing

The owner tests this repo by hand (manual QA). The builder adds the automated tests below.
QA tests, if any, go to the files in run/plan.json.

### Tests to add or extend

| Id | Test | Add / extend | Type | Scenario → expected result | File / suite | Covers |
|---|---|---|---|---|---|---|
| V1 | Account store | add | unit | create; duplicate login in other case → refused; short password → refused; verify right and wrong password; session start, find, expire, end | `ivms777/tests/test_accounts.py` | AC2, AC3, AC4; S2 |
| V2 | Login flow | add | integration | no cookie → `/library?q=x` redirects to `/login?next=…`; login → back to `/library?q=x`; wrong password → one message; `next=https://evil` → `/`; HTMX call → 401 + `HX-Redirect`; `/api/*` → 401; log out → login page | `ivms777/tests/test_web_accounts.py` | AC1–AC4; S3 |
| V3 | Session after restart | add | integration | log in, build a second app on the same data dir, same cookie → still logged in | `ivms777/tests/test_web_accounts.py` | AC5; S3 |
| V4 | First account takes the library | add | integration | rows of owner 1 exist; create the first account → its library, people and voices show them | `ivms777/tests/test_web_accounts.py` | AC6; S2 |
| V5 | Account isolation | add | integration | A and B; A's photo, thumb, original, person, voice, face group, memory, film, chat → 404 or absent for B; B's film language and chat options do not change A's | `ivms777/tests/test_web_accounts_isolation.py` | AC7; S4 |
| V6 | Shared file survives a folder delete | extend | integration | same bytes in A and B; B deletes its folder; drain → A's photo, original and thumbnails stay; B's photo gone | `ivms777/tests/test_folder_deletion.py` | AC8; S5 |
| V7 | App-wide model choice | extend | integration | owner-1 slot row migrates to the app scope; a switch requeues the photos of two owners; both accounts resolve the same model | `ivms777/tests/test_slot_switch.py`, `ivms777/tests/test_migrate.py` | AC9; S6 |
| V8 | Long job per account | add | integration | A's film runs; B's progress fragment shows nothing of A; B's cancel leaves A running; B's prepare queues and starts after A | `ivms777/tests/test_web_accounts_isolation.py` | AC10; S7 |
| V9 | Status call and notice | add | unit + integration | `/api/status` without a session → version, no notice; `web.notice update --in 20` → `update_at` set; new app start → cleared; notice older than 5 min → null | `ivms777/tests/test_update_notice.py` | AC11, AC13; S8 |
| V10 | Banners and upload resume | add | manual (owner) | run `make run-jetson` with a page open → planned banner, then reconnecting, then "new version" + Reload, typed text and scroll kept; start an upload and restart the app → upload completes | the owner's device | AC11–AC14; S8, S9 |

### Existing regression tests to run

| Id | Behaviour to preserve | Existing test / suite | Why run it |
|---|---|---|---|
| V11 | Every current feature in single-owner mode | `ivms777/tests/` (whole suite) | S4 touches every route; `require_login=false` must behave as today (AC15) |

- V1–V9, V11: `cd ivms777 && uv run pytest -q` — offline, fake embedder and fake
  inference from `tests/conftest.py`
- Lint: `cd ivms777 && uv run ruff check .`
- Never drive the running stack (CLAUDE.md): V10 is the owner's manual check.

## Documentation

- `ivms777/docs/design.md` — §2, §3.2, §3.2c, §4.1, §5 diagram, §6, §13: accounts,
  app-wide models, shared files, update notice.
- `ivms777/docs/data-model.md` — the `accounts` and `account_sessions` tables and the app
  scope of `app_settings`.
- `ivms777/docs/ui.md` — login, create account, log out, the update banner.
- `ivms777/docs/plans/30-accounts.md` — the plan snapshot.
- `ivms777/README.md` — the first-account note and `IVMS777_REQUIRE_LOGIN`.
