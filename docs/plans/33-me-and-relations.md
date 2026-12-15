# PLAN 33 — TECH-76: "me" and relations

- **Issue:** TECH-76 — https://linear.app/sadensmol/issue/TECH-76
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §6 (`people.relation`), §11 (*A tribute about me* and the
  composition flowchart), §11.1 (*A story told by me names who is who to me* and the film
  flowchart's story box), §13 (`/people/{id}`); `docs/data-model.md` (`people`,
  `people_one_me`); `docs/ui.md` (`/people`, `/people/{id}`); `docs/memories.md`.
- **Builds on:** plan 28 (people), plan 32 (tributes).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

The People tab did not know which person is the owner, so a story could not be told
"from my name" and could not say "my wife" about a person in a photograph. The owner now
marks one person as "me" and gives the others one relation to them. A film told by me
names who is who to me, and a tribute about me is told by me, in the first person.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | One column, `people.relation`, holds `me` or a relation, or NULL. | A person is me, or has one relation to me, or nothing; two columns could disagree. |
| D2 | 17 gendered relations: wife, husband, son, daughter, mother, father, brother, sister, grandmother, grandfather, grandson, granddaughter, aunt, uncle, niece, nephew, friend. | The issue names "wife, children etc."; Russian needs the gender in the phrase («моя жена», «мой сын»). |
| D3 | Marking another person "me" moves the mark; a partial unique index keeps one "me" per owner. | No dead-end refusal (CLAUDE.md); the database guards writes outside the app. |
| D4 | Relation labels reach the story only when the teller is me. | A relation is relative to the owner; "my wife" is false when someone else tells the story. |
| D5 | A tribute about me stays a tribute, with the same funny tone, told by me in the first person; its title still names me. | Plan 32 D9 set one funny tone for tributes. |
| D6 | The film of a tribute about me is told by me with any narrator; who speaks follows the narrator rules. | The issue asks for a memory told in my name; the narrator rules are not in scope. |
| D7 | "Me" is read when a tribute is written or a film is built, never stored in the tribute. | One fact in one place. |
| D8 | `people.relation` is an added column, with no schema version change of its own. | Added columns are ensured on every migrate. |

Not in this work: chat and search by relation, labels on the photo page, a narrator
chosen from "me".

## 3. Steps

1. **Store** — `db/schema.sql`, `db/connection.py:_ADDED_COLUMNS`: `people.relation`
   and `people_one_me`. `ingest/people.py`: `Relation`, `Person.relation`,
   `set_relation`, `me_person`, `relations_by_name`.
2. **People pages** — `web/people_api.py`: `POST /people/{id}/relation`;
   `web/templates/_relation.html`, `person.html`, `_people_cards.html`; `i18n/ru.json`.
3. **Film** — `feed/signals.py`: `relation_phrase`, `with_relations`. `feed/build.py`:
   the teller is me for a tribute about me or my chosen saved voice; the story pass reads
   the labelled lines; `decisions["story"]["teller_is_me"]`.
4. **Tribute** — `albums/tribute.py`: the first-person prompt for a tribute about me.

## 4. Tests

`tests/test_people_relation_qa.py`, `tests/test_web_people_relation_qa.py`,
`tests/i18n_qa/test_people_relation_ru_qa.py`, `tests/test_feed_me_teller_qa.py`,
`tests/test_tribute_me_qa.py`, `tests/test_design_docs_me_qa.py`. The tone of a
first-person tribute and of a film told by me is checked by hand on the live app.
