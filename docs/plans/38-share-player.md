# PLAN 38 — TECH-84: the share-link player on the internet

- **Issue:** TECH-84 — https://linear.app/sadensmol/issue/TECH-84
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2, §3.1, §3.2 (login and password of a link, on the
  internet), §5 (diagram), §6 (`share_links.login`, `password_hash`), §11.4, §13, §14.
- **Builds on:** plan 31 (share links, TECH-60), plan 30 (accounts).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A share link (plan 31) opened only on the LAN, where `app` runs. The owner wants a
small, separate player that serves the same links to the internet through a Cloudflare
tunnel, from the main app's database, while the main app may be down. A link can also
ask for a login and a password. In a test on a Mac the link works while `make player`
runs and stops after `make player-stop`; in production the player and the tunnel are
always live.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | The player is a top-level `player` package, run as its own uvicorn process over the main app's database (read-only) and data folder. | The issue asks for an app that runs without the heavy main app. |
| D2 | One store: plan 31's `share_links`. The player adds an address, not a second kind of link. | Owner decision (TECH-84, merge with main): "It should work with main app database." |
| D3 | The viewer routes move to `web/share_viewer.py`; `app` and the player both register them. | One set of rules: the people-name rule, the 404s, the password and the headers never differ between the LAN and the internet. |
| D4 | On the internet a link is named by a JWT (PyJWT, HS256, `sub` = link id, `exp` = expiry); the player refuses the stored token. The key is `IVMS777_SHARE_SECRET` or `data_dir/player/share.key` (0600), never in the database. | A copy of the database alone opens nothing on the internet; the row still decides (revoke, expiry). |
| D5 | Optional login and password on the link (`share_links.login`, `password_hash`), set together on **Share…**; enforced on both hosts; the unlock cookie is a JWT for that link only, 12 h. | The issue asks for a login and a password. |
| D6 | `Referrer-Policy: same-origin` everywhere (plan 31 D5). | The photo leaf reads its same-origin referrer to close with `history.back()`; the token still never leaves the host. |
| D7 | The copied address is the player's (`<public>/s/<JWT>`) while it is reachable, else the app's own. The public address is `IVMS777_PLAYER_PUBLIC_URL`, else cloudflared's `/quicktunnel`. | A quick tunnel needs no setup; a named tunnel keeps links across restarts. |
| D8 | mac: `make player` / `make player-stop`, outside `make up`; `make up` passes the metrics address. jetson, cloud: always-on `player` and `cloudflared` services; no host port for the player. | Owner: test links live only while testing; production always live. |

## 3. Work

1. Design first (§2, §3.1, §3.2, §5, §6, §11.4, §13, §14), `docs/ui.md`,
   `docs/data-model.md`.
2. `pyjwt`; settings `player_public_url`, `tunnel_metrics_url`, `share_secret`,
   `player_port`.
3. `share_links.login`, `password_hash` (schema and column migration);
   `albums/share_links.py`: the password check, `active_link_by_id`, the key, the JWT.
4. `web/share_viewer.py` (moved from `web/share_api.py`) with the login form and unlock;
   `web/share_api.py`: the login and password fields, the copied address.
5. `player/app.py`.
6. `make player`, `make player-stop`, compose services, README.

## 4. Tests

`tests/share_qa/` (QA) covers the player against `share_links`; plan 31's tests keep
covering the LAN pages. A real tunnel is checked by hand.
