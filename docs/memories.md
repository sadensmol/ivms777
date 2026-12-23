# Memories — the composition pipeline

The exact agentic composition pipeline, its persistence, and rebuild mechanics.
Design §11 carries the governing principle (the LLM decides every membership), the
two kinds of memory, and the canonical flow diagram; this file is the steps. Section
references point into `docs/design.md`.

Memories composes the library into named, described *memories* — "A day at Borjomi",
"Family night in Ontario" — not sets of look-alike photos. **The governing
principle:** the LLM decides every membership; heuristics only make the problem
tractable (they hand the agent a small working set, never decide contents). The two
kinds — **event** (time/place-bounded) and **theme** (a thread across time) — overlap
by design: one photo may sit in one event and several themes, which `group_photos`
(many-to-many) supports with no schema change.

## The composition pipeline (all decisions are the agent's)

1. **Pool (cheap, no decisions).** Group the owner's **processed** photos (caption +
   embedding present) into coarse *sessions* by time and ~50 km region purely to
   bound context size — this is not the memory boundary, just a tractable batch the
   agent can read at once. Only processed photos participate, so composition is run
   **after** captioning/embedding. Only still photos participate: an uploaded clip
   (`media_type = 'video'`) is never pooled, offered by the "nearby" tool or counted
   in the rebuild signature, so a film never opens a clip as an image.

   **A stay away from home is one session, not one per day.** The gap that ends a run
   is 6 h at home but **36 h while the region does not change and is not home**
   (`albums/seeds.py`), so a week in Batumi arrives as ONE candidate — people sleep,
   and a flat 6 h gap cut every trip into night-separated fragments. *Home* is simply
   the region holding the most photos; without that exception the wider gap would weld
   months of ordinary days at home into one endless memory.

   **A photo with no capture date still takes part.** Pooling is the only step that
   reads the date, and it only bounds context — so an undated photo is pooled by its
   **upload folder** instead (the directory of its first source path): every undated
   photo from one folder is one session. A scan or an exported set with its EXIF
   stripped would otherwise never reach a memory at all. The `min_size` floor applies
   the same way, and the agent still decides the carve.
2. **Compose events (agent, per session).** For each session the agent reads compact
   per-photo summaries (date, place, caption, tags) and **decides the carve** — one
   memory, or several chapters, or skip — pulling extra context on demand via bounded
   tools (similar photos, facet lookups, photos nearby in time, same-subject
   retrieval) so it can reach *across* sessions when an event spans a pool boundary.
   It returns each memory as `{title, description, photo_ids[]}`.

   **A drop list never empties a kept memory.** `drop_photo_ids` is for the odd
   outlier; a reply with `keep: true` whose drops would leave fewer than two photos
   contradicts itself (a small model listed every id), so the drops are ignored and
   the whole candidate is kept. A one-photo candidate is still skipped.

   **The place in a summary is a NAME, never coordinates** — `Borjomi, Georgia`, read
   from the `place_city`/`place_country` facets (§6.2); a photo whose place cannot be
   named reads "place unknown". Raw lat/long used to be passed straight through, and a
   small model can neither recognise nor hide it, so it produced titles like
   "Activities in a location on December 1, 2023" and descriptions ending "at
   coordinates 42.17, 42.93" (design §11: a place is a name a person recognises;
   coordinates live on `/photo` alone).

   **The summary also carries the day's spine, from EXIF** — a single `Facts —
   When: 2023-11-25, Saturday, morning · Where: Tbilisi, Georgia · Camera: …` line per
   cluster, from the facets stage (§6.2). The captions say what is in a frame; this
   says what the day *was*, and it is what turns "photos of a street" into "a Saturday
   morning in Tbilisi". **Technical tag dimensions are withheld** (`composition`,
   `palette`, `quality`): fed "sharp, top-down, pastel" the model wrote them into the
   prose ("a moment filled with sharp, joyful holiday cheer") and they crowded out the
   tags that carry meaning.

   **Voice — what holds the photos together, not a story.** The title is short and
   names the town; the description is 1-2 plain sentences that **say what joins the
   photographs**: the occasion or the thread, where, and when. A cake with a number is
   a birthday and the number is the age ("her 4th birthday"), a lit tree with gifts is
   Christmas. It **tells no story** (design §11): no feelings, no mood, no first
   person, no beginning or ending — the film tells the story, steered by its idea
   (design §11.1). It never mentions the photos themselves — no "image", "picture",
   "shows", "captures" — never retells the photo lines one by one, and never lists
   objects or colours.

   **The prompt is deliberately SHORT.** The long version — every rule spelled out,
   ~450 tokens — read well but a 2B model obeyed its first few lines and dropped the
   rest, so the voice rules at the bottom never landed; it answered in inventory prose
   ("Another image shows a man and a young girl beside a cake box"). Fewer, blunter
   sentences with the voice first is what changed the output. The answer schema stays
   spelled out at the end with **all four keys**, because compressing that part is what
   made the model omit `description` entirely.

   **Nothing is invented.** A 2B model told to be warm filled in the humans it
   expected: two photos of a birthday cake became "Friends gathered around the sweet
   treats". So the rule is hard — **only people a photo line mentions may appear,
   described as it describes them; never friends, family, guests, or a crowd that is
   not there**. The facts come
   from the real place, season, date, and occasion. Tags are hints, not words to
   quote: a `summer` tag on a November day loses to the date. The one thing the model
   may add from its own knowledge is a **short, well-known touch about a place the
   summaries already name** (its mountains, its old town) — the thing a bigger model
   did for free and a 2B one must be told to do. Examples in the prompt are shapes to
   follow, never words to copy: the example title "Christmas at home in Tbilisi" was
   pasted verbatim onto outdoor photos, so no example carries a setting any more.
3. **Discover themes (agent + RAG).** Separately, an agent proposes recurring threads
   — a subject that appears often (the dog), a place, an occasion, a season — and for
   each **retrieves** candidate photos (semantic + tag + facet) then curates the set.
   This is retrieval-augmented: the theme is the query, the agent judges membership.
   Themes deliberately pull photos already in events → overlap.
4. **Reconcile (agent).** A final pass dedupes near-identical memories, merges
   fragments the pooling split, and writes final titles/covers. It merges *memories*,
   never collapses the overlap between an event and a theme.
5. **Persist.** Each memory → `groups(kind='memory')` + `group_photos`; a photo may
   land in many. `params` records how it was built (kind, seed, model) and, under
   `texts`, the memory's title and description in Russian (design §11); a Russian film
   build writes them later when the memory has none (design §11.1). The memory cards show
   them when the UI language is Russian (design §13.2). The swap is
   atomic (`albums/memory_store.py::replace_memories`) and, in the same transaction,
   re-indexes each memory's name/description into `memory_fts` — the index chat's
   memory-show searches (`find_memories`, §10). Rebuilding memories rebuilds that
   index in lockstep, so a memory is findable in chat the moment it exists and a
   dropped memory disappears from search with it.

The event-composition agent's `similar` expand tool (`albums/compose.py`) goes
through the one retriever core — `similar_photos` is a core wrapper (§9.2) — so how
candidates reach the agent changed, but the agent still decides every membership
itself, unchanged.

## Cost and rebuild

**Cost is bounded (§9.1's batch, offline exception to the one-call rule):**
per-session and per-theme agent loops are capped at a few rounds and tool calls; the
whole build is signature-guarded and run only on demand.

**Rebuilding.** Manual only ("Rebuild memories"), on a **background thread**, one
build at a time per process, signature-guarded (owner photo count + newest
`updated_at`, stored in each memory's `params`) so opening the tab never silently
re-runs the agent; the tab flags **stale** when the signature moves. Because only
processed photos participate, **rebuild after captioning/embedding completes**.

**A build says what it did.** It logs its candidates, every skipped candidate with
the reason and the model's raw reply (`keep=false`, a missing title/description,
fewer than two photos, unparseable output), and how many it kept. The `albums`
loggers write to the terminal and to `<data_dir>/memories.log`, so "I clicked and
nothing appeared" is answerable after the fact.

> The earlier heuristic seed→curate (one time/place run → one memory, minus
> outliers) is superseded by the above: it let a distance rule, not the model, decide
> contents, could not produce overlapping or thematic memories, and fragmented one
> outing across nearby spots. The coarse time/region seeder is kept **only** as the
> step-1 pooling that bounds context — never as the decider.

**Tributes are not part of a build.** A tribute (design §11) is a memory of kind
`tribute` about one person, written on its own by `albums/tribute.py` from the photos the
owner chose on the review page and the story the owner chose or wrote (`params.prompt`).
A person can have several tributes, each with its own photos and story. The atomic swap,
the stale signature and the stored count all leave tributes out, so Rebuild memories keeps
every tribute with its id, notes and films. Retell of a tribute keeps its own photos and
its story and writes it again, in place. A tribute about the owner's "me" person is
written, and retold, in the first person by me (design §11).

**A deleted memory is not remembered.** The owner can delete one memory or tribute from
its card (design §11). A deleted tribute stays deleted; its person can still have others.
A deleted event or theme memory may come back on the next Rebuild memories: the build
composes every event and theme again from the library and knows nothing of the delete.

The `groups`/`group_photos` tables — reserved and unused in the earlier design — now
back Memories. They remain available for a future "save this album" action on the
live organizers.

## Playing a memory

A stored memory can be **played** as a fullscreen feed — Ken Burns photo motion, an
animated caption overlay, a generated soundtrack and an optional generated narration.
The mechanics live in design §11.1; what matters here is how it relates to a build:

- **Presentations are prepared per memory AND per language, on demand — never in
  bulk.** A memories
  rebuild composes tens of memories; generating audio for all of them would be an
  hour of GPU time for slideshows nobody asked to watch. The Play control prepares
  the one memory the user opened.
- **A rebuild invalidates every presentation, by cascade.** `memory_presentations`
  is keyed on `group_id` with `ON DELETE CASCADE`, and `replace_memories` deletes
  the old groups — so no presentation can survive into a memory it was not made for.
  The generated WAVs are pruned on the next prepare run.
- **The people a film names come from people, never from voices.** Each shot's brief
  carries `people=Ann, Bob`: the names of the persons whose face groups hold a face in
  the photograph (design §6, §11.1), read from `people`. A person with face groups and
  no voice is named; renaming the person changes the name the next film sees. Who
  narrates the film is a separate choice (a saved voice or a preset, §11.1).
- **Playback needs no model.** Only preparation does, and only the `voice` and
  `music` slots (§4.1) — either of which may be `off`, leaving a feed that is still
  perfectly watchable.
