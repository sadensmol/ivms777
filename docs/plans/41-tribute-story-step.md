# PLAN 41 — TECH-210: the tribute review page looks finished and is easy to use

- **Issue:** TECH-210 — https://linear.app/sadensmol/issue/TECH-210
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §11 (*Tributes*: the suggestions and the story field), §13
  (`/organize` and the review page).
- **Builds on:** plan 36 (the tribute review page and its suggested stories).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

The review page had no styles: raw thumbnails with browser checkboxes, three suggested
stories as long one-line grey buttons, each starting with a "Story one:" label the model
copied from its prompt, a tiny three-row field and a plain Create button. The owner
called it unusable. Now the photos are a grid of square thumbnails with a clear checked
state, the stories are readable cards without the label, the field grows and counts its
characters, and Create is the one primary button with its reason beside it.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | The whole review page is reworked: the photo grid and the story step. | The owner called the whole page unusable. |
| D2 | Suggestions are wrapped cards; the card whose text is in the field is marked. | A story of two sentences must be readable in full; the mark shows which idea is used. |
| D3 | The prompt shows the model placeholders, not "story one", and a leading "Story <n>:" / "История <n>:" label, where <n> is a number or an ordinal word, is removed from each answer. | The example taught the label; the strip covers answers that still carry it. |
| D4 | The field is labelled optional, grows with its text and counts "N / 1000". | The 1000-character cap and the empty-story default were invisible. |
| D5 | Create is the primary button; outside 2–24 photos a line beside it says why, and a refusal shows in the same place. | A disabled Create gave no reason, and a refusal showed at the top of a long page. |
| D6 | The styles live in one block of `web/static/app.css`; the checkboxes stay real, visually hidden form controls. | The page loads only `app.css`; the posted choice and keyboard use stay as they were. |

## 3. Steps

1. **Suggestions** — `albums/tribute.py`: the answer example and the label strip.
2. **Markup** — `web/templates/tribute_review.html`, `web/templates/_tribute_stories.html`.
3. **Look** — `web/static/app.css`, the tribute review block.
4. **Script** — `web/static/tribute-review.js`: card mark, growing field, count, reason line.
5. **Russian UI** — `i18n/ru.json`.
6. **Docs** — `docs/design.md` §11, §13; `AGENTS.md` (the finished-UI rule).

## 4. Tests

`tests/test_tribute.py` (the label strip and the prompt example),
`tests/test_tribute_review_js.py` (cards, field, count, reason line),
`tests/test_web_tributes.py` (the progress bar, Suggest again apart, the Russian texts).
The look of the page on a wide and a narrow window is checked by hand on the live app.
