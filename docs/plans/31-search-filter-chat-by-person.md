# PLAN 31 — TECH-63: search, filter and chat by person

- **Issue:** TECH-63 — https://linear.app/sadensmol/issue/TECH-63
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §2, §9, §9.1, §9.2, §10 (*Chat by person*), §13 (`/library`);
  `docs/ui.md` `/library`; `docs/chat.md`; `docs/retrieval.md`.
- **Builds on:** plan 27 (faces and grouping), plan 28 (people own face groups), plan 30
  (naming a face on the photo page).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

Faces were found, grouped and named, but no search, filter or chat answer read the
names. The library could not show the photos of one person, a search for "Anna" ran a
picture search for the word, and chat counted "photos of Anna" as a caption keyword.
This plan starts search, filter and chat by person.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | Filter, search box and chat in one minimal slice. | The issue names all three, and they share one filter. |
| D2 | A person is a HARD filter (`person=<id>`), built once in `search/people.py` and used by the library filter clause and the core's `_hard_filter`. | §9: explicit user predicates are hard; §9.2: one place narrows photos. |
| D3 | Two or more people mean photos that hold all of them. | "Anna and Bob" asks for both in the photo. |
| D4 | Names are matched by text: case-blind, whole words, longest first; no model. | Deterministic, testable, works when the planner is down. Inflected forms are not matched. |
| D5 | The URL carries person ids; the chip shows the current name. | A rename keeps the filter; ids are never reused. |
| D6 | Chat ranks a person's photos by SigLIP on the rest of the question, then the newest. | A name means nothing to the image model. |
| D7 | A question naming a person is a library question (never refused; router `none` → person search). | Guardrails refused "where is Anna" before. |

## 3. Steps

1. Docs first: design §2, §9 (+ mermaid), §9.1, §9.2, §10 (+ mermaid), §13; ui, chat,
   retrieval docs; roadmap.
2. `search/people.py`: `people_in_text`, `only_filler`, `person_filter`, `person_where`,
   `person_photo_counts`, `photos_of_people`.
3. `search/retriever.py:_hard_filter` honours `person`.
4. `web/app.py`: `person` in the filter clause, the kept params, the chips and the
   People sidebar group (`_facet_sidebar.html`); the search box matches names before the
   planner.
5. `chat/agent.py`: person count in `direct_answer` and `count_photos`; person-aware
   `search_library` and agentic `search`; `chat/context.py` adds `people:`;
   `web/app.py:chat_stream` treats a named person as on-topic.

## 4. Tests

`tests/test_people_search_qa.py` (AC1–AC7), `tests/test_chat_people_qa.py` (AC8–AC12),
`tests/test_design_docs_people_search_qa.py` (AC13), and `tests/test_search_people.py`
for the name match and filter helpers.
