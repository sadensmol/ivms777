# PLAN 39 — TECH-22: an administrator account and free user tokens

- **Issue:** TECH-22 — https://linear.app/sadensmol/issue/TECH-22
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2, §3.2 (the administrator, free tokens), §6
  (`accounts.tokens_granted`, `tokens_spent`), §10 (diagram: the token step), §13
  (nav, `/admin/accounts`).
- **Builds on:** plan 30 (accounts, TECH-43).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

The owner asked for "an admin account where users can have some free tokens", and gave
no more detail. This plan builds the smallest useful version. The device owner's account
is the administrator. Every other account gets a free token allowance. A chat question
or a film Prepare spends one token. The administrator sees the balances and grants more.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | The administrator is the first account (id 1), computed from the id: no role column, no promotion. | The first account already owns the device's library. |
| D2 | A token buys one chat question (every one) or one accepted film Prepare; all other model work stays free. | These are the two model actions a user starts most directly. Only the chat stream counts model tokens, so real model tokens cannot be counted across actions. |
| D3 | Tokens left = `IVMS777_FREE_TOKENS` (default 100, at least 0) + `tokens_granted` − `tokens_spent`. | Old accounts need no backfill, and a new setting reaches every account at once. |
| D4 | One conditional `UPDATE` spends a token. | Two actions racing for the last token never both get it. |
| D5 | At zero, the chat answers a fixed refusal: no model call, no saved turn. A Prepare gets 402. A token is never refunded. | The refusal comes before any model work. The administrator can grant tokens back. |
| D6 | With login off, nothing costs a token and `/admin/accounts` is 404. | Login off is the single-owner app from before accounts. |

## 3. Work

1. Design first (§2, §3.2, §6, §10, §13), `docs/ui.md`, `docs/data-model.md`,
   `docs/roadmap.md`, `README.md`, `AGENTS.md`.
2. `accounts.tokens_granted`, `tokens_spent` (schema and column migration);
   `Settings.free_tokens`.
3. `accounts/store.py`: `Account.is_admin`, `AccountRow`, `list_accounts`,
   `tokens_left`, `spend_token`, `grant_tokens`.
4. `web/accounts_api.py`: the request's account, `spend_for`, `/admin/accounts` and the
   grant route; `admin_accounts.html`; the nav count and link; Russian texts.
5. `web/app.py`: spend on `/chat/stream` and `/feed/{key}/prepare`.

## 4. Tests

The store rules are in `tests/test_accounts.py`. The routes, the charging and the
refusals are in `tests/test_web_accounts_qa.py`. The Russian texts are in
`tests/i18n_qa/test_pages_ru.py`.
