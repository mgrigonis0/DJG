# SHP-Harmo: app design spec

**Status:** living document, not final. Started 16 Dec 2026, last updated 17 Dec 2026 (10:03).

This records the app's functional design as Martynas described it in the project chat. It is meant to be safe and
retraceable, so it keeps his own terms and does not merge, simplify or add functions he has not decided on.
Every point carries the time of the message it comes from (UTC, 16 Dec 2026 unless a date is given), so it can be
traced back to the conversation.

How to read it:

- **Decided** means Martynas said it.
- **Open** means he has said it is undecided, or it has not been answered yet.
- **Not adopted** lists ideas Claude suggested that he rejected or held back, so they are not mistaken for decisions.
- Nothing here is a UI layout. Placement on screen is still open for almost everything (see section 11).

Martynas's framing for the whole list (19:20): "not limited to", "the functions will be quite open ended",
"this Is not concrete, Im open to suggestions". Current focus (19:38): "the core look/feel/workflow/ease-of-use/intuition/usefulness".
First versions are "for getting a feel for this Idea, Is It okay, what Is It lacking, etc." (19:38).

---

## 1. Form of the app

- **Standalone desktop app**, "for now" (17:12). Earlier he was unsure between a Max for Live device and a standalone (10 Dec, 08:26).
- **Not too big, but scalable if needed** (17:12).
- **Can sit on top of other programs if needed, but not necessarily** (17:12).
- The proposal and wireframe Claude made at 17:18 (`DJ Graph desktop app: proposal v0.1`, `DJ Graph app wireframe`)
  were made without being asked and are **not** the basis of this spec (17:24). Their contents (three window sizes,
  Tauri, "now playing" set by hand) are not decisions.

## 2. Library tab

- "first of course Is the library tab" (19:20). No further detail given yet.

## 3. The graph workspace

### 3.1 What it is

- The place where **construction of the graph** happens, and/or **note taking** (19:20).
- "This needs thinking" (19:20).
- **One foundation, different uses:** "they all use the same foundation, which Is a modular workspace that houses
  tracks In selected sequences ... same workspace environment, different usage" (19:44). Claude confirmed this is
  the meaning, and that it is about how the modes relate, not about merging functions (19:38, 19:44).

### 3.2 Shape of a graph

- It **might be one line from A to Z, but doesn't have to be**: "you have options to construct It however you want" (19:44).
- **Branches:** a graph can branch "where you want", and branches "can go In several directions" (19:38).
- **Rejoining:** branches "may tie up In some place and continue as one no longer split, so you have options where to go" (19:38).
  The purpose: "several routes you can take depending on how you want the music to go, but Inevitably end up at the same track" (19:20).
- **Branchings can be saved** (19:20).
- **The same track on different branches** of one graph: "definintely allowed" (20:58).
- **A track is not played twice in a set**, "for now" (20:58).

### 3.3 Transitions (A→B)

- The user can mark a pairing **A→B, "not vice versa"**, so transitions are directed (19:20).
- Each transition can carry a **subjective 1 to 5 rating** of how good the transition is (19:20).
- Transitions can carry **notes** (19:20, 19:38).
- A rating is about **the pair in general, not tied to specific points in time**, "for now" (20:08).

### 3.4 Getting track suggestions inside the graph

Tracks are offered depending on several factors (19:20):

- **Subsequent tracks**: the next track after a chosen one.
- **Backwards**: "you can ask a track backwards" (a track that would come before).
- **In between**: "maybe you need a track In between several already chosen tracks".
- **Merging track**: on saved branches, "you can later on ask for a merging track, that would fit".
- **Insert a track based on chosen filters** at any point (19:38).

What can influence the offerings:

- **Filters** (section 5).
- **A desired pre-drawn energy curve over a timespan**: "a mechanic I've been thinking about" (19:20).
- In on-the-fly play also **user evaluation** and **whether the user has notes on that transition** ("so as a filter maybe") (19:20).

### 3.5 Harmonic analysis in the workspace

- "somehow Incorporate the harmonic analysis Into this to evaluate where a transition might work when mixing an
  upcoming track" (19:20).
- It "should be pretty easy to use If you wanna use It live, as you're playing your set" (19:20).
- See section 6 for the per-play-position comparison.

## 4. Workspace modes

"The workspace might have a few modes" (19:20). All three use the same workspace (19:44).

1. **Pre-setting**: construct a set (19:20). This is the pre-constructed graph of section 3.2, with branches,
   rejoins and inserted tracks (19:38).
2. **On the fly**: play without any pre-graphing. You are suggested tracks based on filters, user evaluation,
   and whether the user has notes on that transition (19:20). **On-the-fly play gets recorded** (19:38) and **saved** (19:38).
   A saved play is not a separate thing that has to be turned into a graph: "there's no turning anything Into anything.
   Its saved, therefore on the workspace and a workspace Is a workspace" (20:58). So it can be edited like any graph.
   Only the graph is saved, with no separate log of order or times: "maybe the graph alone for now. this looks like a
   versioning or offspringing, or logging function" (22:35).
3. **Play from a pre-made graph**: "play out of a pre-meditated graph" (19:20). Nothing is logged or saved separately
   for now: "since I played an existing set, there's no new save there seperately. maybe for now, nothing gets logged,
   It's just a followable graph" (21:08).

## 5. Filters and weighting

- The most basic principle of finding a match is **key, BPM and energy**, "but these are just filters basically,
  which even those can be nullified per freedom of usage" (19:47). So every filter is optional.
- **Energy is a full factor**, not a light one: "I didnt say that energy Is a light factor, I only meant that It Is
  a factor and can be a filter or not" (19:59).
- **Choosing what you're looking for:** when asking for a next track, "I'd want to be able to choose what Im looking
  for more or less" (19:59).
- **Weights:** "filters may have selectable weights on them (maybe)" (19:59). "It may come down to sliders" (20:00).
- **Undecided on purpose:** "there's so much functionality, It's hard to say what will be useful, what will be
  clutter, what will need to be right on your nose to choose and adjust, what's extra functionality, which Is
  unavoidably not so on your nose" (19:59).
- **No simplification before an alpha/beta:** "let's not get Into simplifications before any of this Is tied Into
  at least a alpha/beta version" (20:00).
- **User's own custom tags work as filters** (section 7.2).
- **Saved filter presets:** a filter combination can be saved as a preset, "that would be lovely to have" (20:59).
- **Cold start:** a new user has no ratings or tags, so the first suggestions rely on the off-the-shelf metrics,
  "which are exactly key, bpm, energy" (20:08).

### 5.1 BPM and pitch

- **Digital mixing:** key lock keeps everything in the original pitch, though it still produces artifacts if a
  track is stretched or compressed too much (20:08).
- **Vinyl:** pitching matters most there, and "this can be filtered out somehow surely for vinyl compatibility" (20:08).
  - Claude's note, not a decision: about 6% of pitch change moves the key by one semitone, so a vinyl option could
    work out each track's key at the tempo it would be played at (20:08, Claude).
- **Tempo as a guide** (10 Dec, 08:33): BPM is "mostly a guide to tell what the original tempo of the track is".
  Tracks of similar BPM will more often sound good even when beatmatched, because they aren't stretched or
  compressed and keep "their original energy and compositional Intent".
- **Comparisons are computed only when needed:** "the comparisons would happen only at a time of graph drawing or
  Intentional comparison" (15:49), not for the whole library up front.

## 6. Harmonic and energy comparison by play position

- "remember, the harmonic and energy comparison per play position, this needs a place" (19:44).
- **Placement is undecided:** "not sure how to position It In the UI yet or anything" (19:45).
- **Importance:** "a pretty core function, But not ultra core" (19:47).
- Claude floated one place for it (on the A→B link, also shown live when about to mix) as a first thought only (19:44). Not decided.

Background from earlier design talk (10 Dec), describing what this comparison is:

- It covers **the whole track**, not only intro/outro: "the middle works with middle, this part here with these parts" (10 Dec, 08:33).
- It measures **the actual notes** sounding in each part, not just the overall key (10 Dec, 08:33).
- **Use case:** "Im In the middle of a track, It's playing, and then I see a suggested next track, and I see which
  sections of the upcoming track are offered as best meshing musically" (10 Dec, 08:33).
- **No stem separation needed**: it is informational guidance (10 Dec, 08:33).
- Shown as **red to green** colouring with mixes between: green most meshing, red pretty bad (10 Dec, 08:38).
- It is **music theory, not frequency interaction**: wrong notes in melodies and chords sound inharmonic in any
  register (10 Dec, 08:39). A separate "low end gets muddy" warning was dropped as redundant, since "no one plays two
  basslines at once" (10 Dec, 08:40). Bass still counts harmonically, because even filtered it carries its upper
  harmonics (10 Dec, 08:41).
- Research and the working mockup: [`docs/research/Harmonic compatibility for DJ mixing.md`](../research/Harmonic%20compatibility%20for%20DJ%20mixing.md),
  [`harmonic-meshing/`](../../harmonic-meshing/).

## 7. The user's own layer

### 7.1 One global layer

- "for now all user subjective Input Is a global layer, which can be used to filter/choose/construct the graph
  layer/find tracks through filtering" (20:08).
- **Notes and ratings are saved globally** "for now" (20:08). Rating A→B in one graph applies everywhere, including on-the-fly play.

### 7.2 Custom tags ("your own filters")

From 19:38:

- The user can **create their own filters**, which "mean something only to him".
- They work **like creating tags**: you give a tag **a symbol and/or a name**.
- You can assign **that tag plus a rating** to **a track or a transition**.
- The tag's rating is **1 to 5**, and a tag can be added with the rating **left untouched** (20:58).
- Purpose: "the freedom to create your own workspace with your own custom markings".
- Tags are **searchable**, which "helps with finding what you need".

### 7.2.1 Track ratings

- Tracks have a **plain rating** of their own: "plain rating as well. tag Is a secondary way of rating something" (20:58).
  The scale is not stated; 1 to 5 like transitions is assumed until confirmed.

### 7.3 Notes

- Notes on **transitions** and on **independent tracks** (19:38).

### 7.4 Key ambiguity and corrections

- Martynas questioned the need for corrections in general ("are you this unconfident In the algo naming the key?") (19:38).
- He accepts that sometimes "there Isnt just one key that fits", so the app may let you **change it to something
  universal**, or **assign a few keys**, by checking what the algorithm offers as its **next best key** (19:38).
- Overriding energy readings was suggested by Claude (19:21) and not taken up.

## 8. History and saved data

The app "will have to have history" to remember (19:38):

- The user's **ratings on transitions**.
- **Notes** on transitions or independent tracks.
- The user's **constructed graphs**.
- **On-the-fly plays**.

## 9. Preview

- **Preview: yes** (19:38). Claude's suggestion was cueing/previewing a track inside the app before committing to it (19:21).

## 10. Later, not now

- **DJ software connection** (importing library and cues, exporting sets, detecting now playing): "might be for
  later, for first versions, not essential ... these pimp-outs ... either doesn't come or comes way later, when the
  core Is solid" (19:38).
- **Versioning** (undo, several versions of a graph or set): "probably, but not the current focus" (19:38).
- **Logging plays** (what was played, in what order and when, kept apart from the graph): seen as "a versioning or
  offspringing, or logging function" (22:35), so later. This covers plays from a pre-made graph too (21:08).
- **Mapping tracks onto the energy curve by how long each actually plays**: "might need to come a bit later In the
  progression, these are pimp-my-ride sort of additions, we need a good core first. If we cement the first steps
  wrongly, might be troublesome to backtrack later" (20:08). The pre-drawn energy curve itself (3.4) is part of the idea.

## 11. Open and undecided items

1. **Library tab** contents and behaviour (section 2).
2. **Graph workspace** design as a whole: "this needs thinking" (19:20).
3. **Filter weighting**: whether filters have selectable weights, and whether as sliders. Which controls should be
   "right on your nose" and which are extra (19:59, 20:00).
4. **Placement of the per-play-position harmonic and energy comparison** in the UI (19:45).
5. **How the harmonic analysis is incorporated** into the workspace and into live use (19:20).
6. **How the pre-drawn energy curve works** as a mechanic (19:20), and play-length timing (later, 20:08).
7. **Whether user notes act as a filter** in on-the-fly play ("so as a filter maybe", 19:20).
8. **Vinyl compatibility**: how pitch/key is handled for vinyl (20:08).
9. **Half-time and double-time BPM matching**: asked (20:01), not answered yet.
10. **How far a track may be pitched** (BPM tolerance): asked (20:01), not answered beyond the key lock and vinyl points.
11. **Key ambiguity**: whether to offer "something universal", several keys, or the next best key, and how (19:38).
12. **Ratings tied to mix points** within a pair: not for now (20:08), so possibly later.
13. **Per-graph meaning of ratings/notes**: global "for now" (20:08), so possibly revisited.
14. **Window size and always-on-top behaviour** in practice (17:12).
15. **Filter presets with graphs**: a graph does not remember which preset was used, for now (21:08); could come later.
16. **Logging plays from a pre-made graph**: not for now (21:08), so possibly later.
17. **Track rating scale**: assumed 1 to 5 (20:58).
18. **Going off-script while playing from a pre-made graph**: when you add a track that isn't in the graph, is that
    step added to the graph, or not saved at all? Parked for later (17 Dec, 10:03).
19. Anything Martynas "might've missed": "as we build, I can always come back to It" (19:44).

## 12. Not adopted (Claude suggestions, kept for the record)

- **Merging next / previous / in-between / merge into one "find a track" question** (19:21). Martynas: "dont rush to
  put things Into one, first make sure you understand what I want from this - the functionalities" (19:38).
  The four ways of asking stay listed separately (3.4).
- **Three-state filters (off / prefer / must) instead of weights** (19:59). Rejected: "such simplification Is not okay" (20:00).
- **Energy as a lighter factor** (Claude's misreading, 19:47). Corrected at 19:59.
- **The 17:18 proposal and wireframe** (section 1).

## 13. Related constraints from earlier work

- **Commercial use is possible**, so shipped code must not include Essentia or other copyleft/non-commercial parts
  (11 Dec, 04:58 to 05:02). Essentia is used only as a cross-check that never ships. Permissive libraries need their
  licence notices included.
- **Current analysis** is key detection plus energy v3.1 with an energy curve per track. Martynas settled on these
  "for now" (15:25). It takes about 1 to 2.6 hours for 1000 tracks on a 2015 MacBook Pro, still to be tested by him
  (16:31, 16:44). See [`pipeline/`](../../pipeline/) and [`energy/`](../../energy/).

---

## Change log

- **16 Dec 2026, 20:58**: tag ratings 1 to 5 and optional (7.2); plain track ratings (7.2.1); same track allowed on
  different branches but not played twice in a set (3.2); a saved play is a workspace graph like any other (4).
  Saved filter presets (5, 20:59). Playing from a pre-made graph logs nothing for now, and a graph doesn't remember
  its filter preset for now (4, 21:08). Open items 15 to 17 added.
- **17 Dec 2026, 10:03**: open item 18 added (going off-script while playing a graph), parked for later.
- **16 Dec 2026, 22:35**: on-the-fly play saves the graph alone; logging plays moved to later (4, 10). Data model: [`data-model.md`](data-model.md).
- **16 Dec 2026**: first version, from the project chat discussion of 16 Dec 2026 (17:12 to 20:09 UTC), plus
  background from 10 and 11 Dec.
