# ivms777 — lasting rules

Rules the owner set in an issue that every later change must keep. `CLAUDE.md` loads
this file.

## The share-link player stays a separate, thin app (TECH-84)

Share links (`share_links`, `docs/design.md` §3.2) have ONE store and ONE set of viewer
pages, `web/share_viewer.py`. Two processes serve those pages: `app` on the LAN, and the
**player** (`player/`, §11.4) on the internet through the Cloudflare tunnel. The player
serves links while the main app, the worker and the models service are all down.

- Keep the player its own process. Never fold it into `app` or make it need `app`; never
  make `app` the internet-facing host of the links.
- Never add a second share store or a second copy of the viewer pages. A rule of the
  viewer (the people-name rule, the 404s, the password, the headers) lives in
  `web/share_viewer.py`, so the LAN and the internet answer alike.
- The player imports no `web.app`, no model library and nothing that loads a model. It
  needs no models service.
- The player only reads: a read-only connection to the main app's database, the WAVs and
  the thumbnails. It writes nothing and runs no migration.
- On the internet a link is named only by its JWT; the player refuses the stored token.
  The signing key is never stored in the database.
- In compose the player depends on no other ivms777 service and publishes no host port;
  only cloudflared reaches it. In production the player and the tunnel are always live;
  on a Mac they run only while `make player` runs.

## Web UI looks finished (TECH-210)

- Every page, control and job state uses the app's own look (`web/static/app.css`) and is easy to use: never ship browser-default buttons or fields, never a long text as a one-line button, never a tiny scrolling text field; a page's main action is one clear primary button.

## Memory language

- Memory and tribute cards, their photo headers, and chat memory cards follow the interface language, including language switches without rebuilding; use stored text with English fallback and keep the film, chat-index, and stage-2-plan exceptions in [docs/design.md §11 and §13.2](docs/design.md).

## Make video uses anemica (TECH-186)

- Make video is the ONLY feature whose photographs leave the box: they go to anemica, our own service (a rented Vast.ai GPU and R2, deleted after 7 days). Every other inference stays on hardware you control (design §1, §11.2).
- Only the models service talks to anemica; `app` and `worker` reach it through the models service, like every model.
- The anemica address, its caller token and the R2 read token are secrets held only by the models service: never in the repo, the database, a log, a page, an API reply or a stored error. The address and token come from Settings, else from the models service environment; the R2 token only from that environment (TECH-216).
- The administrator alone sets or clears the anemica address and token in Settings. `app` writes them to one private file of the data folder, and only the models service code reads the pair file; Settings shows only their source and the token's last 4 characters (TECH-216).
- The anemica address and token are one pair: a Settings pair overrides the environment pair as a whole, and a token is never sent to an address from the other source (TECH-216).
- The anemica address and token cannot change while a video runs or waits, so every video job can still be cancelled (TECH-216).
- A film job on a rented GPU costs money: every way out of a video job (Cancel, failure, an app restart) cancels the anemica job.

## Model downloads (TECH-208)

- `make run-jetson` pre-fetches every model the jetson profile uses, including the gemma GGUF and projector and the face model, before it reports "up"; a failed download fails the target.
- A model download never runs inside a loader's readiness timeout: a load whose weights are not on disk waits for the download or fails with a clear message, and it never restarts the download from zero in a loop.
- A model's offline weight lookup asks for the same files as its download (the catalog `files`, else the whole snapshot), so a cache that holds only those files loads.
- `make run-jetson` ends with one call each to image embedding, caption, face detection, speech and speech recognition; any answer other than 200 fails the target.
- The Jetson models image installs a pinned, board-tested torch and torchvision pair from the cu132 index, never the newest by chance; change the pair only after the smoke step passes with it on the board.
- `spacy-curated-transformers` stays excluded from the lock: spaCy imports it on load, and it broke Kokoro on a newer torch.

## Uploaded media (TECH-62)

- Uploaded-video indexing uses the existing models gateway and memory budget; app, worker and player never load indexing models.
- Folder deletion removes uploaded photos, videos and their derived library data through the worker; it never changes source-disk files and retains bytes still used elsewhere.

## Photo stacks

- Keep near-duplicate stacks as reversible library presentation; never alter source folders or exact-copy identity.
- Keep cover choices and removal exclusions through re-indexing; removed photos never automatically rejoin a stack.
- Preserve viewer ancestry and grid state; long stacking jobs expose a named stage, percentage and Cancel. Follow [docs/design.md §6.3 and §13.1](docs/design.md).

## Administrator and free tokens (TECH-22)

- The first account (id 1) is the only administrator. Only it sees all accounts and grants tokens, on `/admin/accounts`.
- A non-administrator spends one free token on each chat question, each film Prepare and each Make video (TECH-186); with none left the action is refused before any model work. A new model action a user starts states in `docs/design.md` §3.2 whether it costs a token.

## Map privacy and navigation

- Serve map tiles, scripts, styles, fonts and icons from the app itself; never load third-party map resources while browsing.
- Keep the map center, zoom, selected photo grid and its scroll when a photo leaf closes; follow [docs/design.md §13.1](docs/design.md).
- Keep the Map view available on mac, jetson and cloud, with English and Russian interface text.

## Private sharing

- Private links give account-free, read-only access to one memory or album; preserve random tokens, optional expiry, active-link management, revoke, and metadata/name privacy in [docs/design.md §3.2](docs/design.md).

## Watched-folder uploads

- Watched-folder upload runs on the photo computer and uses the browser's existing hash-probe-then-send flow; the app never walks source folders.
- Watch mode only reads source folders: never change, move, rename, delete, or add files there, including journals and caches; see [docs/sync-cli.md](docs/sync-cli.md).

## Account security (TECH-207)

- Account email (second-factor codes, email confirmation, password restore) is sent only through Cloudflare Email Service, and the bot check of the public account forms is Cloudflare Turnstile; use Cloudflare for every external capability of the account pages.
- Every login needs the password and a one-time code sent to the account's confirmed email; never offer a password-only login. Without the Cloudflare email settings the account pages refuse with a clear error.
- The Cloudflare API token and the Turnstile secret are secrets of the `app` environment only: never in the repo, a log, a page, an API reply or the database.

## Test suite

- Keep tests and helpers with their feature, not in ticket-specific or QA-round files or folders; use tables for variations of one rule.
- Assert meaningful behavior, not raw HTML strings or project source/configuration/documentation structure; enforce required static architecture rules through lint.
- Never remove the last automated protection for access boundaries, input validation, money/state integrity, or staging/production regressions.
- The offline weight lookup of every pinned model is tested with the real `huggingface_hub` over a local cache with no network; a faked Hub library alone never proves that a model loads.
