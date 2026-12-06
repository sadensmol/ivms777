# PLAN 35 — TECH-82: every film tells its photos in the order they were taken

- **Issue:** TECH-82 — https://linear.app/sadensmol/issue/TECH-82
- **Repo:** `ivms777` only.
- **Design:** `docs/design.md` §11 (*Tributes*), §11.1 (stage 1 *Signals*, the story
  pass, the conductor, *EVERY FILM PLAYS IN CAPTURE-TIME ORDER*, *The film never goes
  back in time*, and the story node of the film flowchart).
- **Builds on:** plan 24 (memory movie), plan 26 (voice copy: the per-sentence match),
  plan 32 (tributes).

This plan is a snapshot of one unit of work. The design is the current state.

## 1. Goal

A film told its photos out of time order: it opened on a photo from the end of the day,
then went back to the start and called it "after". The film read the photos in the order
the memory agent chose, the story writer was given no times, and every sentence's photo
match stood, even when it went back. Every film — memory, tribute, edited narration,
wordless — now plays its photos in the order they were taken and never goes back in time.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | The film reads a memory's photos sorted by capture time; the stored order breaks ties. | Memories and tributes built before play in time order with no rebuild and no migration. |
| D2 | Only films change. The Organize album, the chat memory card, the waiting screen and the agent prompts keep the stored order. | The issue is about stories and films; the agents' order still groups the album. |
| D3 | Undated photos come after the dated ones, in stored order. | They have no place in time; `ingest/people.py` already orders them last. |
| D4 | Each photo line of the story prompt ends ` · YYYY-MM-DD HH:MM`, added after the line is cut to fit; the matcher's listing is unchanged. | Cutting removes the end of a line, so a time added before the cut is lost first. |
| D5 | A time guard (`story.in_time_order`) replaces "votes stand" and the allowed return. It keeps the most passages that never go back, then the most different photos, then the earliest passages; the rest hold the photo before them. | The owner rejected both a late photo first and a return to an early one. A forward-only walk would freeze a film whose first match is the last photo. |
| D6 | `memory_order` reads the proposed photos, before the guard; `held` names the passages the guard changed. | After the guard the photos are always in order, so a diagnostic on them says nothing. |
| D7 | The guard also covers an edited narration; its words never change. | The owner said "any story". |
| D8 | The conductor never reorders a film, with or without a script. | A wordless film could otherwise be reordered. |

## 3. Steps

1. **Read** — `feed/signals.py:read_signals` orders by `shot_at IS NULL, shot_at, rank`;
   `ShotSignal.taken()` gives `YYYY-MM-DD HH:MM`.
2. **Tell** — `feed/story.py:write_story(times=…)`; `_tell` ends each dated line with its
   time after the cut; the extension calls see the same lines; both telling prompts state
   the order and the rule "TELL IT IN THIS ORDER" / "РАССКАЗЫВАЙ В ЭТОМ ПОРЯДКЕ".
3. **Guard** — `feed/story.py:in_time_order`; `match_photographs` sets the final photos
   with it and fills `Story.held`.
4. **Build** — `feed/build.py` passes `times`, records `decisions["story"]["held"]`, and
   always calls the conductor with `keep_order=True`.
5. **Design** — `docs/design.md` §11, §11.1 and the film flowchart.

## 4. Tests

`tests/test_feed_time_order_qa.py`, `tests/test_feed_build_time_order_qa.py`,
`tests/test_design_docs_time_order_qa.py`; the old-rule tests in `tests/test_feed_story.py`,
`tests/test_feed_build.py` and `tests/test_feed_build_teller_qa.py` now expect the guarded
photos and the dated lines. How the stories read is checked by hand on the live app.
