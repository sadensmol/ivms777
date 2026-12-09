# ivms777 — lasting rules

Rules the owner set in an issue that every later change must keep. `CLAUDE.md` loads
this file.

## The shared-film player stays a separate, thin app (TECH-84)

The player of shared films (`player/`, `docs/design.md` §11.4) is its own process. It
plays a shared film while the main app, the worker and the models service are all down.

- Never move the player's routes (`/s/<token>`) into `web/app.py` or any other part of
  the main app. Never serve a shared film from `app`.
- The player imports no `web.app`, no model library and nothing that loads a model. It
  needs no models service.
- The player only reads: a read-only database connection, the WAVs and the detail
  thumbnails. It writes nothing and runs no migration.
- In compose the player depends on no other ivms777 service and publishes no host port;
  only cloudflared reaches it.
