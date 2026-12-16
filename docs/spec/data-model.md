# DJ Graph: data model proposal

**Status:** proposal for Martynas to review, 16 Dec 2026. Nothing here is built yet.
Updated the same day (20:58 to 21:08) with his answers on tag ratings, track ratings, repeated tracks, recorded plays and filter presets.

This describes how the app would store its data: tracks and their analysis, A→B transitions, the user's own layer
(ratings, notes, tags), workspace graphs (pre-set or recorded while playing), and history. It follows [`app-design.md`](app-design.md) (the spec) and
refers to its sections as "spec 3.3" and so on. It does not cover any UI.

Rules this proposal keeps to:

- It stores what the spec describes, and nothing it doesn't. Where the spec leaves something open, this document
  **flags it** (marked ⚑ and collected in section 9) instead of deciding it.
- It doesn't merge or simplify functions. The structure should let every function in the spec work as described,
  and leave room for the "later, not now" items (spec 10) without rebuilding.
- Storage sits behind a documented interface (section 8.1), so a co-worker can plug in another way of keeping the data,
  or restructure it, without breaking the rest of the app.

---

## 1. The idea in one picture

There are three layers, and they only point "downwards":

```
 ┌──────────────────────────────────────────────────────────────┐
 │ 3. WORKSPACE   Graphs: nodes + directed links, however made  │
 │                (built in advance or recorded while playing),  │
 │                plus a record of what was played, when         │
 └───────────────▲──────────────────────────────────────────────┘
                 │ every link between two tracks IS a transition
 ┌───────────────┴──────────────────────────────────────────────┐
 │ 2. YOUR LAYER  Transitions A→B: rating 1–5, notes, tags       │
 │ (global)       Tracks: rating, notes, tags, chosen key(s)     │
 │                Tags: symbol and/or name                       │
 └───────────────▲──────────────────────────────────────────────┘
                 │ refers to tracks by a stable track id
 ┌───────────────┴──────────────────────────────────────────────┐
 │ 1. LIBRARY     Tracks (file, artist, title, length)           │
 │                Analysis: key + next-best keys, BPM, energy,   │
 │                energy curve, beats, phrases, per-beat notes    │
 └──────────────────────────────────────────────────────────────┘
```

Why it's built this way:

1. **Your layer is global (spec 7.1), so it lives once, not inside each graph.** A rating on A→B is stored on the
   transition A→B itself. Every graph that goes from A to B looks up that same record, so a rating made
   in one graph shows up everywhere, including on-the-fly play.
2. **Your layer never depends on the analysis.** Analysis can be re-run (energy is on its fourth version already) and
   your ratings, notes and tags stay attached to the track, not to one analysis run.
3. **Graphs only hold structure** (which track comes after which). All meaning (ratings, notes, tags) comes
   from layer 2, so nothing is duplicated and nothing can get out of step.

---

## 2. Tracks and analysis (layer 1)

### 2.1 Track

One record per track in the library (spec 2).

| Field | What it is |
|---|---|
| track id | Internal number. Everything else refers to this, never to the file path. |
| file path | Where the audio is. Used for analysis and preview (spec 9). |
| file fingerprint | A hash of the audio, so a moved or renamed file can be recognised as the same track. ⚑ F1 |
| artist, title | From the file's tags. |
| duration | Seconds. |
| added at | When it entered the library. |

### 2.2 Analysis results

One record per track **per analysis run**, labelled with the algorithm versions that produced it (for example
"key pipeline 16 Dec, energy v3.1"). The newest run is the one the app uses. Keeping the version lets the app tell which
tracks need re-analysing after an algorithm update, without touching your layer.

What the current pipeline produces, and so what gets stored (from `pipeline/djg_fast.py`, `harmonic-meshing/score.py`
and `merge_stable.py`, `energy/energy.py`):

**Small values (used for filtering and searching across the library):**

| Value | Source today |
|---|---|
| Key (e.g. F# minor, Camelot 11A) | key pipeline |
| **Ranked key candidates** with their scores: the best key, the next best, and so on | key pipeline (see note) |
| BPM | key pipeline (beat tracker) |
| BPM | energy (its own tempo vote, 59/64 within 4% of Mixed In Key) ⚑ F2 |
| Tuning offset and its confidence | key pipeline |
| Energy number (1–10), quietest and peak values | energy v3.1 |
| Energy ingredients (flatness, brightness, pulse, …, 0–1 each) | energy v3.1 |

**Bulky values (used when looking at one track or comparing two):**

| Value | Size for a 3-minute track |
|---|---|
| Energy curve, kick and tension curves, one value every 0.5 s | ~3 × 400 numbers |
| Beat times and bar times | ~400 + ~100 numbers |
| Phrases at several lengths (auto, 4, 8, 16 bars), each with its notes (chroma), scale, chord, mask, tonal score and energy | ~80 phrases |
| Notes per beat (the `R` matrix the play-position comparison uses) | ~400 beats × bands × 12 notes |
| Waveform peaks for display | ~1,600 numbers |

The small values are ordinary columns so the library can be filtered and sorted fast. The bulky values are stored as
one compressed block per track, read only when that track is opened or compared. That matches spec 5.1: comparisons
are computed "only at a time of graph drawing or intentional comparison", not for the whole library up front.

**Note on next-best keys (spec 7.4).** Today `score.py` tries all 24 keys and keeps only the winner. To offer the
"next best key" the pipeline needs a small change: keep the ranked list with scores instead of just the top one. No
new analysis, the numbers are already computed and thrown away. The data model stores the list.

### 2.3 Your key choice per track

Kept separate from the analysis, in your layer, because it's your input and must survive re-analysis (spec 7.4).

| Field | What it is |
|---|---|
| track id | Which track |
| key mode | "as analysed" (default), "my chosen keys", or "universal" ⚑ F3 |
| chosen keys | One or several keys, in your order, when key mode is "my chosen keys" |

When key mode is "as analysed", filters use the analysis key. Otherwise they use your keys. The analysis keys are never
overwritten, so you can always go back and see what the algorithm offered.

---

## 3. Transitions A→B (layer 2)

One record per **ordered** pair of tracks (spec 3.3). A→B and B→A are two different records.

| Field | What it is |
|---|---|
| transition id | Internal number |
| from track, to track | A and B. The pair is unique: there is only ever one A→B. |
| rating | 1 to 5, or empty if not rated. About the pair in general, not a mix point (spec 3.3). |
| created at, updated at | For history (section 7) |

Notes and tags on a transition hang off this record (section 4).

**When does a transition record exist?** As soon as anything links A to B: you rate it, note it, tag it, put A→B in a
graph (which includes playing B after A, section 6). A transition with no rating, notes or tags is simply
"this pair has been used".
This means the app can answer "have I ever played or planned A→B?" and "show every graph that goes A→B" from one place.
⚑ F4 asks whether that is wanted.

**Room for later:** ratings tied to mix points (spec 11.12) would add a separate "mix point rating" list under the
transition, without changing the transition itself. Per-graph ratings (spec 11.13) would add an optional "graph" field
to a rating. Neither is built now.

---

## 4. Your layer: notes and tags (layer 2)

### 4.1 Notes

Notes on **transitions** and on **independent tracks** (spec 7.3).

| Field | What it is |
|---|---|
| note id | |
| on | either a track or a transition (exactly one) |
| text | The note |
| created at, updated at | |

Stored as a list, so a track or transition can hold one note or several. ⚑ F5 asks which.

The "does the user have notes on this transition" filter in on-the-fly play (spec 3.4, open item 11.7) needs only to
ask "does this transition have any notes", which this supports either way.

### 4.2 Tags (your own filters)

Spec 7.2: you create a tag with **a symbol and/or a name**, then assign **that tag plus a rating** to **a track or a
transition**. Tags are searchable and work as filters.

Two parts:

**Tag** (the definition, made once):

| Field | What it is |
|---|---|
| tag id | |
| symbol | Optional. ⚑ F6 (what a symbol is) |
| name | Optional, but a tag must have a symbol or a name or both |
| created at | |

**Tag assignment** (each time you put a tag on something):

| Field | What it is |
|---|---|
| tag id | Which tag |
| on | either a track or a transition (exactly one) |
| rating | 1 to 5, or left empty: a tag can be put on without touching its rating (20:58) |
| created at, updated at | |

A tag can be put on a given track or transition only once (re-assigning changes its rating). Searching "all tracks with
tag X" or "transitions with tag X rated 4 or more" is a single lookup on the assignment list.

Why the tag and its assignments are split: renaming a tag or changing its symbol then updates it everywhere at once,
and a tag can exist before it's used.

### 4.3 Track ratings

Tracks get their own plain rating, as transitions do. A tag is a secondary way of rating something (20:58).

| Field | What it is |
|---|---|
| track id | |
| rating | 1 to 5, or empty if not rated. ⚑ F8 (scale assumed to match transitions) |

It sits in your layer, next to the track, so it survives re-analysis like everything else you enter.

### 4.4 Filter presets

A saved, named combination of filters and their settings, to pick again later (20:59, "that would be lovely to have").

| Field | What it is |
|---|---|
| preset id | |
| name | |
| settings | Which filters are on, their values (key, BPM range, energy, your tags, ratings, …) and their weights |
| created at, updated at | |

Which filters exist and how weights work (sliders or otherwise) is still open (spec 5, 11.3). So the settings are
stored as one flexible block of named values rather than a fixed column per filter: adding a filter or changing how
weights work later doesn't change the table, and older presets still load (a filter they don't mention is simply off).
A graph does not remember which preset was used with it, for now (21:08, F18).

---

## 5. Graphs (layer 3)

Spec 3.2: a graph might be one line A to Z, or branch "where you want" in several directions, and branches may
rejoin and continue as one. Branchings can be saved. All three workspace modes use the same foundation (spec 3.1, 4).

### 5.1 Structure

A graph is a set of **nodes** (a track placed in the graph) and **links** (a directed "this can follow that" between
two nodes).

```
 Linear:        A ──▶ B ──▶ C ──▶ D

 Branching:            ┌──▶ C1 ──▶ D1
                A ──▶ B┤
                       └──▶ C2 ──▶ D2 ──▶ E2

 Rejoining:            ┌──▶ C1 ──▶ D1 ──┐
                A ──▶ B┤                ├──▶ F ──▶ G
                       └──▶ C2 ─────────┘
```

All three are the same structure: a node with two outgoing links is a branch, a node with two incoming links is a rejoin.
No special "branch" object is needed, so any shape you draw can be stored.

**Graph**

| Field | What it is |
|---|---|
| graph id | |
| name | |
| created at, updated at | |

**Node**

| Field | What it is |
|---|---|
| node id | |
| graph id | Which graph |
| track id | Which track sits here |

Nodes are separate from tracks, so the same track can sit on several branches of one graph, which is allowed (20:58).

**One rule: a track is not played twice in a set, for now (20:58).** In graph terms: no route you could follow
through the links may pass the same track twice. The storage checks this when a link is added. Adding a link X→Y is
refused if any track that can come before or at X (following links backwards) also comes at or after Y (following links
forwards). Because every such pair really does lie on one route through X→Y, the check refuses exactly the forbidden
cases and nothing else. Two branches that each hold the same track and later rejoin are fine, because no single route
goes through both branches. A side effect: a graph can never loop back on itself, since a loop would replay a track.
That answers F16. As this rule is "for now", it lives in one function in the storage code and can be lifted later
without changing the data.

**Link**

| Field | What it is |
|---|---|
| graph id | |
| from node, to node | Directed |

Every link points from a node with track A to a node with track B, so every link **is** the transition A→B from
section 3. The app finds the rating, notes and tags for a link by looking up that transition. Nothing about meaning is
stored on the link itself.

### 5.2 How the suggestion functions use it

The structure supports each way of asking for a track (spec 3.4) without merging them:

| Function (spec 3.4) | What the data gives it |
|---|---|
| Subsequent track | the chosen node's track → candidates B, with any existing A→B ratings, notes, tags |
| Backwards | the chosen node's track as B → candidates A, using the B side of transitions |
| In between | the nodes before and after the gap → candidates that fit both sides |
| Merging track | the ends of two or more branches → candidates that fit all of them |
| Insert by filters | any point in the graph → same, with the chosen filters |

Filters, weights and the pre-drawn energy curve are inputs to those requests. Filter combinations can be saved as
named presets (4.4); a graph doesn't store its preset, for now (F18). Whether a curve is saved with a graph is open. ⚑ F11

### 5.3 Saved graphs

A graph is saved as a whole, branches included (spec 3.2 "branchings can be saved"). ⚑ F12 asks whether a single
branch also needs to be saved or reused on its own.

Layout on screen (where nodes are drawn) is a UI matter, not covered here. A position field can be added to nodes
later without changing anything else.

---

## 6. Recorded plays are graphs too (layer 3)

Spec 4: on-the-fly play gets recorded and saved; you can also play from a pre-made graph.

Martynas (20:58): there is no turning anything into anything. A recorded play is saved, so it is in the workspace,
and "a workspace is a workspace". So there is **no separate kind of object for plays**. Whatever the mode, what gets
saved is a graph from section 5, and it can be opened, branched and edited like any other.

- **On the fly:** playing starts a new graph. Each track you play becomes a node, linked from the one before. When you
  stop, you have a linear graph, and it's already a normal graph.
- **From a pre-made graph:** you follow the graph, choosing a route at each branch. **Nothing is logged and nothing
  new is saved, for now** (21:08): "since I played an existing set, there's no new save there separately ... It's just
  a followable graph."

For on-the-fly play there is one thing the graph alone stops showing once you edit it (for example add branches to it
afterwards): *which route was actually played, in what order, and when*. So an on-the-fly play also keeps a small
**play record** next to its graph. It's a log, not a second structure: it points at the graph's own nodes.
⚑ F17 asks whether even this is wanted.

**Play record** (one per on-the-fly play)

| Field | What it is |
|---|---|
| record id | |
| graph id | The graph it belongs to |
| started at, ended at | |

**Played step** (one per track played, in order)

| Field | What it is |
|---|---|
| record id | |
| position | 1, 2, 3, … |
| node id | Which node of the graph was played |
| track id | Kept too, so the record still makes sense if that node is later edited away |
| at | When it was marked as played, if known ⚑ F13 |

Each pair of consecutive steps follows a link, which is a transition A→B (section 3), so rating or noting a transition
while playing lands in the same global layer. The "not twice in a set" rule from 5.1 applies here as well: a play
record can't hold the same track twice.

If logging plays from pre-made graphs is wanted later, the same play record can be attached to those graphs too,
without changing anything else.

---

## 7. History

Spec 8 lists what the app must remember: ratings on transitions, notes, constructed graphs, on-the-fly plays.
In this model that is simply everything in layers 2 and 3, stored permanently, with a "created at" and "updated at" on
each record. Play records are history by nature.

What this does **not** include is a record of every change (who changed what rating when, undo, older versions of a
graph). The spec puts versioning in "probably, but not the current focus" (spec 10). It can be added later as a
change log next to the current tables, without changing them. ⚑ F15

---

## 8. Storage

**Recommendation: SQLite, in two files.**

| File | Holds | Why separate |
|---|---|---|
| `library.db` | Tracks, your layer (ratings, keys, transitions, notes, tags, filter presets), graphs and their play records | This is the irreplaceable part. It stays small (a few MB even with thousands of tracks), so backing it up or syncing it is easy. |
| `analysis.db` | Analysis results, including the bulky per-track blocks | Can always be rebuilt from the audio (about 1 to 2.6 hours per 1,000 tracks on the 2015 MacBook Pro). Larger: roughly 0.5–1 MB per track. |

Why SQLite:

- It's one ordinary file per database, no server to install, which suits a standalone desktop app (spec 1).
- It's used by most desktop apps for this kind of job, and can be read by any language and by free tools if you ever
  want to look inside or export.
- It handles the lookups this needs ("all transitions from A rated 4+ with tag X") quickly, with indexes.
- Its licence is public domain, so it's fine for commercial use (spec 13).
- It scales well past a large DJ library (tens of thousands of tracks) if the app grows (spec 1 "scalable if needed").

The split into two files is a recommendation, not a requirement. One file would also work, it's just bigger to back up.

Pairwise comparisons (harmonic meshing by play position, spec 6) are computed when needed, not stored as user data.
If speed calls for it later, results can be cached in `analysis.db` and thrown away when either track is re-analysed.

### 8.1 Storage sits behind an interface, so it can be swapped

Martynas asked (16 Dec, 20:18) for this part to be built so that a co-worker can plug in their own way of keeping the
data, or restructure it, without breaking everything. So the rest of the app never talks to SQLite directly. It talks
to a small, documented **data interface**, and SQLite is just the first thing plugged in behind it.

```
  Workspace, library, suggestions, filters, analysis runner   (the rest of the app)
                              │  calls only these operations
                              ▼
        ┌──────────── data interface ────────────┐
        │  LibraryStore        AnalysisStore      │
        └─────────────────────────────────────────┘
                 ▲                      ▲
        SQLite (default)       anything else: JSON files, Postgres,
                               a co-worker's own format, an in-memory test store
```

Rules that make swapping safe:

1. **Only the storage code knows about SQL, tables or files.** Nothing outside it imports SQLite or writes a query.
2. **The interface speaks in the records of sections 2–6** (Track, Analysis, KeyChoice, Transition, Note, Tag,
   TagAssignment, Graph, Node, Link, Play, PlayStep), as plain data objects. Not table rows, not database handles.
3. **Ids are opaque.** The app passes them back and never does arithmetic on them, so another store can use text ids,
   UUIDs or file names.
4. **Two separate stores**, matching the two files: `LibraryStore` (your data, irreplaceable) and `AnalysisStore`
   (rebuildable). One can be replaced without touching the other.
5. **One shared test suite** that any implementation must pass (create a transition, rate it, tag it, build a branching
   graph, refuse a link that would play a track twice, record a play, re-analyse a track and check the ratings
   survive, …). A new store is "done" when the suite is
   green. This is what stops a restructure from silently breaking things.
6. **The stored layout carries a version number**, and each store migrates its own data forward when the layout
   changes. Changing the tables inside SQLite is then a private matter of the SQLite store.

The operations, grouped by area. Names are a sketch for the developer; each maps directly to a section above.

```text
LibraryStore
  tracks        add_track(path, fingerprint, artist, title, duration) -> Track
                get_track(id) / list_tracks(query) / update_track_path(id, path)
                set_track_rating(track_id, rating | none)                       (4.3)
                find_track_by_fingerprint(fingerprint)                          (F1)
  keys          get_key_choice(track_id) / set_key_choice(track_id, mode, keys) (2.3)
  transitions   get_or_create_transition(from_track, to_track) -> Transition    (3)
                get_transition(from_track, to_track)
                list_transitions(from_track=?, to_track=?, min_rating=?, tag=?)
                set_transition_rating(transition_id, rating | none)
  notes         add_note(target, text) / update_note(id, text) / delete_note(id)
                list_notes(target)                     target = a track or a transition (4.1)
  presets       save_preset(name, settings) / update_preset(id, ...) / delete_preset(id)   (4.4)
                list_presets() / get_preset(id)
  tags          create_tag(symbol?, name?) / update_tag(id, ...) / delete_tag(id)
                search_tags(text)
                assign_tag(tag_id, target, rating?) / unassign_tag(tag_id, target)
                list_tag_assignments(tag_id=?, target=?)                         (4.2)
  graphs        create_graph(name) / get_graph(id) / list_graphs() / rename_graph / delete_graph
                add_node(graph_id, track_id) -> Node / remove_node(node_id)
                add_link(from_node, to_node)       refuses a track twice on one route (5.1)
                remove_link(from_node, to_node)
                load_graph(id) -> nodes + links, ready to draw                    (5)
                graphs_using_transition(from_track, to_track)
  playing       start_play_record(graph_id) -> PlayRecord / end_play_record(record_id)    (6, on the fly only)
                add_played_step(record_id, node_id, played_at?)
                list_play_records(graph_id)
                (on the fly = create_graph + add_node/add_link as you go + a play record)

AnalysisStore
                save_analysis(track_id, versions, summary, key_candidates, detail)
                get_latest_summary(track_id)       small values for filtering (2.2)
                get_key_candidates(track_id)       ranked keys with scores
                get_detail(track_id)               curves, beats, phrases, per-beat notes
                tracks_needing_analysis(current_versions)
```

What this costs: one extra layer of code between the app and the database, and the discipline of never bypassing it.
What it buys: the SQLite choice, the table layout, and even the two-file split in section 8 can all be changed later
by editing one part of the app.

### 8.2 Relationship diagram

```mermaid
erDiagram
    TRACK ||--o{ ANALYSIS : "analysed as (one per run)"
    TRACK ||--o| TRACK_KEY_CHOICE : "your key choice"
    TRACK ||--o{ TRANSITION : "is A of"
    TRACK ||--o{ TRANSITION : "is B of"
    TRACK ||--o{ NOTE : "has"
    TRANSITION ||--o{ NOTE : "has"
    TAG ||--o{ TAG_ASSIGNMENT : "used in"
    TRACK ||--o{ TAG_ASSIGNMENT : "tagged with"
    FILTER_PRESET {
        text name
        json settings
    }
    TRANSITION ||--o{ TAG_ASSIGNMENT : "tagged with"
    GRAPH ||--o{ NODE : "contains"
    TRACK ||--o{ NODE : "placed as"
    GRAPH ||--o{ LINK : "contains"
    NODE ||--o{ LINK : "from / to"
    LINK }o--|| TRANSITION : "is (looked up by A,B)"
    GRAPH ||--o{ PLAY_RECORD : "played as"
    PLAY_RECORD ||--o{ PLAYED_STEP : "in order"
    NODE ||--o{ PLAYED_STEP : "route taken"
```

(Analysis lives in `analysis.db`, everything else in `library.db`. The arrow from LINK to TRANSITION is a lookup by
the pair of tracks, not a stored pointer.)

---

## 9. Open questions (⚑)

These are things the spec doesn't settle. The model above leaves room for either answer unless noted.

| # | Question | What the model does meanwhile |
|---|---|---|
| F1 | How should the app recognise a track whose file was moved, renamed, or exists twice? | Stores a fingerprint so it *can* relink; the rule for duplicates is open. |
| F2 | There are two BPM estimates today (key pipeline and energy). Which one does the app show and filter on, or both? | Stores both. |
| F3 | What "something universal" means for a key (spec 7.4, 11.11): matches any key, or something else? | Has a "universal" option, meaning undefined. |
| F4 | Should a transition count as existing just because it's used in a graph or a play, without a rating or note? | Yes, so "have I used A→B" can be answered. Easy to change. |
| F5 | One note per track/transition, or several dated notes? | Stores a list, which covers both. |
| F6 | What a tag "symbol" is: an emoji, a character you type, a colour, an icon from a set? | Stores it as text. |
| F7 | ~~Tag rating scale~~ **Answered 20:58:** 1–5, and can be left empty. | Done (4.2). |
| F8 | ~~Plain track rating?~~ **Answered 20:58:** yes, tags are secondary. Still to confirm: is it 1–5 like transitions? | 1–5 assumed (4.3). |
| F9 | ~~Same track twice in a graph?~~ **Answered 20:58:** yes on different branches; not played twice in a set, for now. | Done (5.1). |
| F10 | ~~Save filter settings?~~ **Answered 20:59:** yes, as saved filter-combination presets. | Done (4.4). |
| F11 | Is the pre-drawn energy curve saved with a graph, or drawn per request? (spec 11.6) | Not stored yet; a graph can gain a curve field later. |
| F12 | Does a single branch need to be saved or reused on its own, apart from its graph? | A branch is saved as part of its graph. |
| F13 | How a play knows a track is being played (you mark it, or later from DJ software, spec 10). | Stores the time if known. |
| F14 | ~~Turn a recorded play into a graph?~~ **Answered 20:58:** nothing is turned into anything; a saved play is in the workspace like any graph. | Done (6). |
| F15 | Does "history" also mean a log of changes (old ratings, edit history)? | Current values plus created/updated times only. |
| F16 | ~~Can a graph loop back?~~ Settled by F9: a loop would play a track twice. | Refused (5.1). |
| F17 | ~~Playing from a pre-made graph: where is it recorded?~~ **Answered 21:08:** nothing logged for now, it's just a followable graph. Still to confirm: should an on-the-fly play keep its small play record (order and times), so the played route stays visible after the graph is edited? | Kept for on-the-fly only (6). |
| F18 | ~~Graph remembers its filter preset?~~ **Not for now** (21:08); you pick a preset when you open a graph. Could be added later. | Not stored. |

---

## Appendix: table sketch

For whoever builds the default SQLite store (section 8.1). Only that store sees these tables; the rest of the app uses the
interface. Names may change.

```sql
-- library.db -------------------------------------------------------------

CREATE TABLE track (
  id            INTEGER PRIMARY KEY,
  path          TEXT NOT NULL,
  rating        INTEGER CHECK (rating BETWEEN 1 AND 5),  -- your rating (4.3), F8
  fingerprint   TEXT,                 -- F1
  artist        TEXT,
  title         TEXT,
  duration_s    REAL,
  added_at      TEXT NOT NULL
);

CREATE TABLE track_key_choice (       -- spec 7.4
  track_id      INTEGER PRIMARY KEY REFERENCES track(id),
  mode          TEXT NOT NULL CHECK (mode IN ('analysed','chosen','universal')),  -- F3
  updated_at    TEXT NOT NULL
);
CREATE TABLE track_chosen_key (
  track_id      INTEGER NOT NULL REFERENCES track(id),
  position      INTEGER NOT NULL,
  key           TEXT NOT NULL,        -- e.g. 'F# minor'
  PRIMARY KEY (track_id, position)
);

CREATE TABLE transition (             -- spec 3.3, directed
  id            INTEGER PRIMARY KEY,
  from_track    INTEGER NOT NULL REFERENCES track(id),
  to_track      INTEGER NOT NULL REFERENCES track(id),
  rating        INTEGER CHECK (rating BETWEEN 1 AND 5),
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  UNIQUE (from_track, to_track)
);

CREATE TABLE note (                   -- spec 7.3, F5
  id            INTEGER PRIMARY KEY,
  track_id      INTEGER REFERENCES track(id),
  transition_id INTEGER REFERENCES transition(id),
  text          TEXT NOT NULL,
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  CHECK ((track_id IS NULL) <> (transition_id IS NULL))
);

CREATE TABLE tag (                    -- spec 7.2
  id            INTEGER PRIMARY KEY,
  symbol        TEXT,                 -- F6
  name          TEXT,
  created_at    TEXT NOT NULL,
  CHECK (symbol IS NOT NULL OR name IS NOT NULL)
);

CREATE TABLE tag_assignment (
  id            INTEGER PRIMARY KEY,
  tag_id        INTEGER NOT NULL REFERENCES tag(id),
  track_id      INTEGER REFERENCES track(id),
  transition_id INTEGER REFERENCES transition(id),
  rating        INTEGER CHECK (rating BETWEEN 1 AND 5),  -- may be empty
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  CHECK ((track_id IS NULL) <> (transition_id IS NULL)),
  UNIQUE (tag_id, track_id),
  UNIQUE (tag_id, transition_id)
);

CREATE TABLE filter_preset (          -- 4.4
  id            INTEGER PRIMARY KEY,
  name          TEXT NOT NULL,
  settings      TEXT NOT NULL,        -- JSON: filters on, values, weights; shape still open (spec 11.3)
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);

CREATE TABLE graph (                  -- spec 3.2
  id            INTEGER PRIMARY KEY,
  name          TEXT,
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);
CREATE TABLE graph_node (
  id            INTEGER PRIMARY KEY,
  graph_id      INTEGER NOT NULL REFERENCES graph(id),
  track_id      INTEGER NOT NULL REFERENCES track(id)
);
CREATE TABLE graph_link (
  graph_id      INTEGER NOT NULL REFERENCES graph(id),
  from_node     INTEGER NOT NULL REFERENCES graph_node(id),
  to_node       INTEGER NOT NULL REFERENCES graph_node(id),
  PRIMARY KEY (from_node, to_node)
  -- "no track twice on one route" (5.1) is checked in code when a link is added
);

CREATE TABLE play_record (            -- spec 4, section 6; on-the-fly plays only, for now
  id            INTEGER PRIMARY KEY,
  graph_id      INTEGER NOT NULL REFERENCES graph(id),
  started_at    TEXT NOT NULL,
  ended_at      TEXT
);
CREATE TABLE played_step (
  record_id     INTEGER NOT NULL REFERENCES play_record(id),
  position      INTEGER NOT NULL,
  node_id       INTEGER REFERENCES graph_node(id) ON DELETE SET NULL,
  track_id      INTEGER NOT NULL REFERENCES track(id),
  played_at     TEXT,                 -- F13
  PRIMARY KEY (record_id, position),
  UNIQUE (record_id, track_id)        -- not twice in a set, for now
);

-- analysis.db ------------------------------------------------------------

CREATE TABLE analysis (
  id              INTEGER PRIMARY KEY,
  track_id        INTEGER NOT NULL,   -- same id as library.db track
  versions        TEXT NOT NULL,      -- e.g. '{"key":"2026-12-16","energy":"3.1"}'
  analysed_at     TEXT NOT NULL,
  bpm_beats       REAL,               -- F2
  bpm_energy      REAL,
  tuning          REAL,
  tuning_conf     REAL,
  energy          REAL,
  energy_low      REAL,
  energy_peak     REAL,
  ingredients     TEXT,               -- JSON
  detail          BLOB                -- compressed: curves, beats, bars, phrases, per-beat notes, peaks
);
CREATE TABLE analysis_key (           -- ranked key candidates, spec 7.4
  analysis_id     INTEGER NOT NULL REFERENCES analysis(id),
  rank            INTEGER NOT NULL,   -- 1 = best
  key             TEXT NOT NULL,      -- 'F# minor'
  camelot         TEXT NOT NULL,      -- '11A'
  score           REAL NOT NULL,
  PRIMARY KEY (analysis_id, rank)
);
```
