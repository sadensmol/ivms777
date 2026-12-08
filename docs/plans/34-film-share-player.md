# PLAN 34 — TECH-84: share a film through a separate player app

- **Issue:** TECH-84 — https://linear.app/sadensmol/issue/TECH-84
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2, §3.1, §3.2, §5 (diagram), §6 (`film_shares`), §11.4
  (new), §14.
- **Builds on:** plan 24 (memory movie), plan 30 (accounts), plan 33 (delete a memory).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A film played only inside the app, behind the login, on the home network. The owner now
shares a ready film as a link. The link plays the film in a small, separate player app,
reached from the internet through a Cloudflare tunnel, while the main app may be down.
Only a person with the link can play it, and a link may also ask for a login and a
password.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | The player is a top-level `player` package, run as its own uvicorn process over the same database (read-only) and data folder. | The issue asks for an app that runs without the heavy main app; a film is WebGL over stored files (§11.1). |
| D2 | The link token is a PyJWT HS256 JWT: `sub` = share id, `exp` = expiry; decoding pins HS256. A `film_shares` row decides. | The issue asks for JWT; the row makes Revoke and the password possible. |
| D3 | The key is `IVMS777_SHARE_SECRET`, else `data_dir/player/share.key` (32 random bytes, 0600), written by `app` on the first share. | Both processes share the data folder; the database holds no secret that opens access (§3.2). |
| D4 | Login and password belong to one link, set together by the owner; they are not an account. | The viewer has no account on the device. |
| D5 | Expiry 1, 7 or 30 days, 7 by default. Revoke deletes the row. | A link on the internet must be able to stop. |
| D6 | A share names the memory id and the language and plays the newest ready film of that pair; it cascades with the memory. | Memory keys are positions; ids are never reused (plan 33 D9). |
| D7 | Quick tunnel by default, named tunnel by `CLOUDFLARED_TUNNEL_TOKEN`; the link address is `IVMS777_PLAYER_PUBLIC_URL`, else cloudflared's `/quicktunnel`. | Zero setup works; a configured tunnel keeps links across restarts. |
| D8 | One `feed-gl.js` for both apps: it reads `data-timeline` and `data-photos` from `<body>` and falls back to today's URLs. | No second renderer (§11.2). |
| D9 | mac: `make player` / `make player-stop`, outside `make up`. jetson, cloud: `player` and `cloudflared` compose services, `restart: unless-stopped`, no host port for the player. | The player must run in the background without the main app. |

## 3. Work

1. Design first (§2, §3.1, §3.2, §5, §6, §11.4, §14).
2. `pyjwt` dependency; settings `player_public_url`, `tunnel_metrics_url` (profile
   default), `share_secret`, `player_port`.
3. `film_shares` table; `feed/shares.py`: the store, the password check, the key, the
   token.
4. `feed-gl.js` takes its URLs from the page.
5. `player/`: the app, its three pages, the privacy headers, the unlock cookie.
6. `web/shares_api.py` and `_share_panel.html`: the Share panel on the film page; Russian
   texts.
7. `make player`, `make player-stop`, compose services, README.

## 4. Tests

`tests/share_qa/` (QA) covers every acceptance criterion: the store's refusals and expiry,
the panel's create, list, revoke and owner scope, the public address, the player's dead,
locked, not-ready and own-film answers, the headers, the player running alone, the script
under node, the run targets and the design text. A real tunnel is checked by hand.
