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

## Memory language

- Memory and tribute cards, their photo headers, and chat memory cards follow the interface language, including language switches without rebuilding; use stored text with English fallback and keep the film, chat-index, and stage-2-plan exceptions in [docs/design.md §11 and §13.2](docs/design.md).

## Make video uses anemica (TECH-186)

- Make video is the ONLY feature whose photographs leave the box: they go to anemica, our own service (a rented Vast.ai GPU and R2, deleted after 7 days). Every other inference stays on hardware you control (design §1, §11.2).
- Only the models service talks to anemica; `app` and `worker` reach it through the models service, like every model.
- The anemica address, its API key and the R2 read token are secrets: they live only in the models service environment, never in the repo, a log, an API reply or a stored error.
- A film job on a rented GPU costs money: every way out of a video job (Cancel, failure, an app restart) cancels the anemica job.
