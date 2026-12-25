# Project status, 23 Dec 2026

Written so that someone with none of the chats can carry on. "Martynas" is the owner and the DJ whose ear is the final
check. Times are track positions unless they are dates.

## In short

- **The app works.** SHP-Harmo is a Mac app that suggests what to mix next by harmony, key, BPM and energy. Martynas has
  the 20 Dec build installed.
- **The app is being split into modules** (Martynas, 22 Dec: "change of plan, we're modularizing"). **Module one is the
  grid**: the definite first beat and the BPM. 4-beat bars only, and **no anomaly detection for now**.
- **Module one works and is measured**: the first bar line is right on 399 of 403 real tracks with a clear answer (the app now:
  84%) and on 208 of 216 made-up tracks. All 4 real misses are flagged as unsure. Tracks without a clear answer are harder
  and score lower. The marker is good to about 1 ms and the BPM to about 0.002 on made-up tracks. Code in
  `pipeline/grid.py`; the app doesn't use it yet. Read
  [`docs/experiments/module-one-grid/README.md`](experiments/module-one-grid/README.md).
- **Martynas, 23 Dec:** the "1" in Blue Hawaii is A (0.00 s), the module's pick. And: "dont worry about the app now, we're
  building architecture now", so module one stays out of the app for the time being.
- **The 16-beat grid with anomalies (PRs 18, 19) is paused**, not thrown away.

## Where the project is going

1. **Original idea:** a DJ helper with a preparation mode and a live mode, a graph of transitions and lookahead.
   Design in `docs/spec/app-design.md` and `docs/spec/data-model.md`. A full alpha of it exists (PR 4), parked.
2. **18 Dec, change of plan:** harmonic mixing became its own simple app. Graphs, tags, notes, playlists and presets
   were taken out of the screens. Their storage tables are still there.
3. **21 Dec, the current aim: algorithmic mixing.** Tracks become strings of 16-beat blocks. Later each block gets tags
   (drums or not, harmonic complexity, thickness) and blocks are matched between tracks. Tags are parked until the grid
   is right. Martynas describes this as "just one part of much bigger project".
4. **22 Dec, change of plan: modules.** One function at a time, each made as reliable as it can be before the next.
   Module one is the grid. Module two has not been named.

## Branches

| Branch | What it is |
|---|---|
| `harmonic-mixing` | **The app. Start new work here.** |
| `main` | Analysis scripts and research only, no app |
| `claude/project-thread-eotior` | A 16 Dec snapshot, and **still GitHub's default branch**, so a plain clone lands on it. Martynas can change that in the repository's Settings; `harmonic-mixing` is the sensible choice |
| `claude/project-thread-ycrr26` | PR 18 |
| `claude/project-thread-mz1r6s` | PR 19, built on `claude/phrase-grid-16-beats` (same commit as PR 18) |
| `claude/beat-tempo-fix` | PR 20 |
| `claude/project-thread-9m8ons` | **Module one.** Contains PR 20 and PR 21 |
| `claude/project-thread-8yqicp` | PR 4 |

## Open pull requests

| PR | Into | What it does | Result |
|---|---|---|---|
| [18](https://github.com/mgrigonis0/djg/pull/18) | `harmonic-mixing` | Phrases are never 24, 40, 48 or 56 bars. The grid is set from the middle of the track; the ends become lead-in and tail | 51 tracks: phrases of 8/16/32/64 bars 73% to 90%; marks on harmony changes 60% to 64%; but clear marks within a bar of a visible change fell from 59% to 51% |
| [19](https://github.com/mgrigonis0/djg/pull/19) | PR 18's branch | The 16-beat grid with anomalies (`grid16()` in `postprocess.py`); phrases start only on the grid | Jam El Mar 11/14 to 16/16 marks on the grid, Miss Kittin 6/8 to 9/9, Mutsumi 12/14 to 14/14 |
| [20](https://github.com/mgrigonis0/djg/pull/20) | `harmonic-mixing` | Fixes tempos that are off by a ratio (such as 3:2) or by 1 to 2 BPM (`pipeline/beatthis.py`) | 59 of 65 tracks unchanged, 6 changed. Muk FM 99.3 to 124 confirmed by ear; the other five not |
| [4](https://github.com/mgrigonis0/djg/pull/4) | `main` | The original alpha with graphs, tags, notes and playlists | Parked. All of it is already in `harmonic-mixing`'s history |

**To merge 18 to 20:** 18 first, then point 19 at `harmonic-mixing` and merge it, then 20.

- PR 20 conflicts with 18 and 19 on one line, `VERSIONS` in `app/backend/djg_backend/analysis/runner.py`. Keep PR 20's
  `key_pipeline` text and the `app_postprocess` number from 18/19.
- 18 and 19 both use `app_postprocess` `'5'`. If 18 is ever installed without 19, change 19's to `'6'`, or tracks already
  analysed won't get the new grid.
- Checked on 22 Dec: all three merged together that way (with `'6'`) pass the app's tests (30 passed, 1 skipped; 12 of 12
  scoring tests). The combination has **not** been run on real tracks or built for the Mac.
- PR 20 makes the app re-analyse the whole library, at about 20 seconds a track per worker on Martynas's Mac.

**Module one's pull request** ([22](https://github.com/mgrigonis0/djg/pull/22), into `harmonic-mixing`) contains PR 20 and PR 21, so merging it covers both.

## Waiting on Martynas

New, for module one:

- **Listen to 10 random tracks** with module one's metronome (asked for on 23 Dec; made by
  `docs/experiments/module-one-grid/auditions.py`, listed in `auditions.csv` beside it). Clips:
  `/mnt/project-files/module-one-grid/auditions/`. Numbers 1, 3 and 9 are marked unsure; 3, 6, 8 and 10 have no answer to
  check against, so Martynas's ear counts most there.
  **Number 6 (epsilon not) is wrong**: Martynas heard it, and the track changes tempo twice, yet was marked sure. Nothing said
  about the other nine yet. The module now flags such tracks as unsure (branch
  `claude/project-thread-y2u454`, on top of PR 22, not merged). The info points below are the plan for gridding each part.

Older, from the 16-beat grid. Only 2 still matters while anomalies are paused:

1. **Listen to two tracks.** Are there really extra beats here?
   - Pierlo, "Deleuze": 8 extra beats at 0:10–0:15 and 8 more at about 2:26. Doubtful: with both, the middle of the
     track misses most of its changes.
   - Professor Kliq, "Bust This Bust That": 4 extra beats at about 0:07.

   If they hold, the silence-plus-pickup rule below goes into PR 19.
2. **Review and merge PRs 18, 19 and 20.**
3. **Say whether to make a Mac build with all three.** This was offered and not answered.

## Architecture: the grid detector as a module (23 Dec; a trial version exists)

Martynas: "we're building architecture now", apart from the app. The detector is one module with fixed ins and outs.

- **In:** a track's audio. **Out:** a list of points in time order, `{ time, bpm, sure }`. Each holds until the next point or the end of the
  track. Beats and bars are worked out from the points, not stored.
- **Where a change goes** (Martynas, 23 Dec): "put the bpm change on the first beat where you're sure and leave the anomalous part marked as
  anomalous". So the old grid stops at the first beat it misses; from there an entry with `bpm: null` marks the stretch as anomalous, with
  no beats; the new BPM starts on the first "1" where its grid is locked.
- **A change must be clear.** Tempo that drifts back and forth, as in live playing, adds no points.
- What reads the points: Martynas will say. Don't ask or guess.
- **Example, epsilon not** (x114559), measured by hand:

  | time | bpm | why |
  |---|---|---|
  | 2.028 | 108 | first full bar |
  | 90.361 | null | first beat 108 misses; the drum comes 32 ms early, already at 124 |
  | 90.810 | 124 | first "1" on 124 |
  | 175.973 | null | the 124 bar before it ends in time, its next "1" never comes |
  | 180.670 | 96 | first "1" on 96; eight bars stay within 2 ms |

  The BPM and beats of the last part are clear, but today's `find_grid` is borderline on it: sure or not depending on where the
  part is cut, because it is short and fades out. A real build needs a test that works on short parts. The browser mockup is an artifact
  in the Claude project.
- **Trial version:** `docs/experiments/module-one-grid/points.py` finds such points by itself. Martynas asked for it to be run on the
  tempo-changing tracks (list in that folder's README); the result is the mockup "Tempo points on ten tracks". On epsilon not it matches the hand-measured points,
  but ends the 124 grid at 174.04 s instead of 175.97.
- **Second trial version** (25 Dec, overnight run): `points2.py` in the same folder. Unseen tests right within a bar: 127 of 160, was 68. A "1" that moves at the
  same BPM is now found from the bar pattern (26 of 40), and through a break at the same BPM the old grid goes on. Real tracks with changes: about 20 of 577, was 34, and nearly all false ones at simple BPM ratios are gone. Okiirobo now goes straight from 150 to 180. Known gaps and scores are in that folder's README
  ("Second trial version"). A larger beat network, or hearing 30 s at a time, was tried and scores
  lower. The mockup shows this version. `pipeline/grid.py` is unchanged.
  Five tracks Martynas sent on 25 Dec each came out as one sure grid; waiting for their ear on them.

## Module one: the grid

- **First marker** = the first bar line at which the music is playing. Pickup beats and silence before it are left out.
- `find_grid(y)` returns `first`, `bpm`, `sure` (False: worth a listen) and `steady` (False: no single grid, such as live
  playing).
- Checked on 372 tracks plus 270 fresh ones, made-up tracks with an exact grid, and tracks with silence added or the start cut off. Results,
  limits, what was tried, and how to run it all again: [`module-one-grid/README.md`](experiments/module-one-grid/README.md).
- There is no outside answer key for the "1", so the scores are against agreement between sources and answers judged by eye.

## The 16-beat grid (paused on 22 Dec)

### Rules Martynas set

- A block is 16 beats and a half block is 8. Extra or missing stretches of 4 beats are real too.
- Anything that breaks the 16-beat count is an **anomaly**. Only a shift that never corrects itself moves the grid.
  If the extra beats add up to a multiple of 16, the track keeps one straight grid.
- It has to work on any kind of track. No training on, or tuning to, tracks marked by hand: "good math is important".
  Martynas's ear only checks the result.

### How PR 19 does it

Each strong change in the music votes for a grid position. Changing position mid-track costs 1.5 times a typical strong
change (`GR_SWITCH`), needs at least 2 strong changes in favour (`GR_NEED`), and the first and last 4 bars don't count
(`GR_EDGE`). Voting by the strongest changes got 14 of 14 of Martynas's tracks right. Anchoring on the first, last or
middle mark was worse.

### Checked by ear

| Track | Where | Extra beats |
|---|---|---|
| Jam El Mar, "Stab" | 5:07–5:11 | 8 |
| Miss Kittin & The Hacker, "The Beach" | 3:40–3:43 | 8 |
| Citylife | 3:27–3:31 | 8 |
| BMX Hero | 0:54 | 4 |

For BMX Hero, the full set is 0:09–0:11, 0:55–0:57, 1:23–1:25 and 2:17–2:20: 4 beats each, 16 in all, so its grid is
straight. Martynas first confirmed 1:49 for the third one, then pointed to 1:23
instead; its exact end (1:25 or 1:31) was never settled. Masarima (8 beats at 0:43–0:46) was
found by the code and not checked by ear. Mutsumi's shifts cancel out (2:00 to about 3:28), so it is straight.

### Newest finding, in no pull request yet

PR 19 misses some of BMX Hero's extra beats. An experimental version finds all four, and leaves Jam El Mar, Miss Kittin,
Citylife and Mutsumi as they were. Code: `docs/experiments/phrase-detection/stem-vs-filters/grid/fma-test/gridx.py`.

| Part | Verdict |
|---|---|
| `gap`: a bar with 2 or more silent beats that ends with sound hints that a 16 starts on the next bar | Keep |
| `opening()`: the first 16 starts with the music, only when the music starts off the grid and a `gap` bar comes before a grid line in the first two 16s | Keep |
| `straighten()`: extra beats adding up to 16 give one straight grid | Keep |
| `start`: the track's start always counts as evidence | Dropped, added false beats to 4 clean tracks |
| `early`: search for earlier spots | Dropped, changed only Osso, for the worse |
| `edges`: count the first and last bars at half weight | Unproven. Changes only Arrepio (8 beats at 2:10), which needs a listen |

### Known weak spots

- On 51 extra tracks, 30 show no warning sign. The others are listed in
  `docs/experiments/phrase-detection/stem-vs-filters/grid/fma-test/results.md`.
- 10 tracks have a single half-bar jump in the bar count: Blue Hawaii, Masarima, Mutsumi, Plattenlieferant, Enzo and five
  of the test tracks.
- Our Ego, Professor Kliq and My Luck have no grid that fits well.
- Up to 9 tracks may have an early anomaly hidden inside the lead-in.

### Tried and rejected

Don't repeat these without a new reason.

- Band filters as grid evidence (9 of 13 tracks, against 12 of 13 for the current detector), alone or combined with it.
- Voting by repetition, checking downbeats against drum hits, one fixed 8-bar position per track, drums entering or
  leaving as evidence.
- Separated stems (Demucs): 27 seconds of processing per minute of audio, too slow for the Mac.
- Drop and outro markers: only 9 of 14 outros found.

## The app today

This describes `harmonic-mixing`, without the open pull requests.

- **Play:** the playing track's waveform with seek and zoom, coloured section strips, a bass meter, and a list of next
  tracks. Filters are Key, BPM, Energy, Harmony, Mix and Track. Each slider is a target, 0 is off, and all active ones
  count equally. Also Normal/Strict, Hide same key, Show played, folder choice, search, and star ratings for tracks and
  for transitions.
- **Reverse mode:** click a section of the next track and the playing track's sections are coloured for how well it fits.
- **Sets:** a plain list of what was played. Keep or delete, nothing else.
- **Library:** add, remove or exclude folders; correct key, BPM or energy, with a way back to the analysed value.
- **Window:** 440 × 820, always on top, fixed width. Needs macOS 12 or later. Intel Macs only for now.
- The app was called DJ Graph until 19 Dec. The bundle id is still `app.djgraph.alpha`.

### How it is built

Tauri 2 window (Rust), HTML/JavaScript screens, and a Python 3.13 background process with SQLite.

| Part | Where |
|---|---|
| Screens | `app/ui/js/app.js`, `api.js`, `scoring.js` |
| Local server | `app/backend/djg_backend/server.py` |
| Analysis queue, folder scan, phrases | `app/backend/djg_backend/analysis/` (`runner.py`, `scanner.py`, `postprocess.py`) |
| Harmony | `app/backend/djg_backend/harmony/` (`barscore.py`, `bassclash.py`, `scorer.py`, `job.py`) |
| Storage | `app/backend/djg_backend/storage/` |
| Key, beats, energy | `pipeline/djg_fast.py`, `beatthis.py`, `energy_core.py`, `fast*.py` |

On the Mac, data is in `~/Library/Application Support/SHP-Harmo/`. `library.db` holds ratings, corrections and sets, so
back it up. `analysis.db` can be rebuilt. The log is `~/Library/Logs/SHP-Harmo/backend.log`; search it for `analysed` to
see the time each track took.

`app/README.md` is partly out of date: it mentions the graph screen and an Apple Silicon build.

### Harmony, energy and speed

- **Harmony** is scored bar over bar with phrases lined up. Green is 70 or more. The Harmony filter ranks by the longest
  green run, up to 64 bars. It replaced an average of the best spots, which Martynas called "a complete bust". Strips
  assume the playing track's bass is cut; the bass meter compares bass with bass. Sections with only drums are striped
  and not scored.
- **Energy** is version 3.1 and settled for now. It matches listener ratings at 0.88. Martynas doesn't want to collect
  ratings by hand.
- **Speed** on Martynas's Mac (2015 MacBook Pro, 2 cores, 8 GB): about 20 seconds a track, two at a time. Some tracks take
  2 to 3 times longer; the decision was to leave that. Results must stay exact, so faster but less precise arithmetic
  was turned down.

## Working on it

```
pip install -r requirements.txt tinytag pytest pyinstaller
python app/backend/djg_main.py --ui app/ui --port 8765 --token dev    # run in a browser
cd app/backend && python -m pytest -q tests                          # backend tests
cd app && npm test                                                   # scoring tests
bash app/build-mac.sh                                                # Mac build, on a Mac
```

- In the cloud, numba 0.68.1 crashed inside librosa's beat tracker. Use a version below 0.68 if that happens.
- **Mac builds** come from GitHub Actions (`.github/workflows/app.yml`). A push that changes `app/` or `pipeline/` on
  `main` or a `claude/**` branch starts one. `harmonic-mixing` is started by hand: Actions, "SHP-Harmo app", Run workflow.
- **Latest build:** [20 Dec, Intel](https://github.com/mgrigonis0/djg/actions/runs/50660849558), up to PR 17. The
  download expires on 20 Mar 2027.
- The repo has been public since 18 Dec so that builds are free.

## How Martynas likes to work

- **Don't build until told to.** Show a mockup or small picture first. A question gets an answer, not a change.
- Short, plain replies. "Dont aim to please, reason it out."
- Back claims with measurements on real tracks, and use only Martynas's own tracks when asked to.
- A speed-up that could change results needs a check that they are the same. Look for growing memory and disk use.
- Screens follow `docs/spec/ui-rules.md`. Red and green at full strength, red for the bass waveform, no needless motion.

## Decisions to keep

- **Keep the current stack** (22 Dec). PyTorch was considered, but it has no Intel Mac builds after 2.2.2.
- **The app may be sold**, so Essentia (AGPL) and madmom's models (non-commercial) must not ship. Check licence notices
  before a launch.
- M4A files, Apple Silicon and Windows builds are out for now.

## Parked

- Block tags, until the grid is right.
- The graph app, with its open items in `docs/spec/feedback-notes.md`, and
  [following live playback](https://claude.ai/artifact/XNdUC8tdmdQUzhQNeeY2of).
- Marking about 10 tracks' phrases by hand, as a check only.
- An idea offered and not answered: try the full-size Beat This! model on the 65 test tracks.
- Optional: pause analysis, or use one worker, while Traktor is running.

## Where everything else is

**In this repo:** `docs/research/` (harmony, energy, phrase detection), `docs/experiments/` (experiment scripts and
notes), `docs/spec/` (design, data model, screen rules, feedback).

**Only in the Claude project's shared files** (`/mnt/project-files/`), because of size or licence:

- Test audio: 51 Creative Commons tracks in `energy/test_tracks_fma/` (also a 412 MB zip), and Martynas's own 14 tracks in
  `uploads/hearth/`, named by id (the names of 12 of them are in `energy/meta.json`, the rest in `runx.py`). The 14 can't be shared.
- Mockups and pictures: `harmonic-mockup/`, `waveform-mockup/`, `alpha-mockup/`, `alpha-mockup-v2/`, and images beside the
  experiments.

**Claude Docs and mockups** (these links need Martynas's account):
[phrase detection](https://claude.ai/artifact/JNfiu4ggRiyYFobUUsAoYx),
[layered harmony](https://claude.ai/artifact/JMcXZzgP2ewBtXPFP8mBK8),
[energy evidence](https://claude.ai/artifact/6S2apXVJxti6Q7bnenpU5f),
[what makes a track energetic](https://claude.ai/artifact/R2Fzrs687KQPT94tUrtdJJ),
[harmonic mockup](https://claude.ai/artifact/JvVcLj42UvGtvHCpbEN9Gk),
[alpha mockup](https://claude.ai/artifact/HvhPf9REGu85vMjmoC8Dbz),
[wireframe](https://claude.ai/artifact/UionPVvNZBndZkt7a9rQdd),
[first proposal](https://claude.ai/artifact/AARKVYi1MLpCvxvKWPt3ye).
