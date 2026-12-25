# Module one: the grid (first marker and BPM)

23 Dec 2026. The code is [`pipeline/grid.py`](../../../pipeline/grid.py), one function: `find_grid(y)`. Its tests are in
`app/backend/tests/test_grid.py`. **The app does not use it yet.**

## What was asked

Martynas, 22 Dec: "finding the definite first beat (beat not meaning a drum, beat meaning the very start of the grid) of the
grid of the track and the bpm as accurately as possible". Only 4-beat bars, no anomaly detection for now. "Landing that
first grid marker where it's supposed to be is crucial."

## What "first marker" means here

**The first bar line (the "1" of a 4-beat bar) at which the music is playing.**

- One, two or three pickup beats before the first full bar are left out. So is silence.
- A track that opens on an off-beat hi-hat, or fades in, still starts at the bar line just before that sound.
- Steady noise before the music (vinyl) doesn't count as music.
- If the count shifts by half a bar later on, the grid is the one that fits most of the track.

Why this one: in 4,609 tracks gridded for DJs (EDM-CUE metadata, MIT) the grid starts within one beat of the start of the
file in about 100%, the first bar line is within the first half second in about 95%, and the tempo is a whole number in
about 98%. In our test tracks the sound starts exactly on a beat in about 210 of 310, and in 93% of those that beat is the
"1"; most of the rest are pickups.

## Results

BPM, timing and which beat is the "1" are scored apart, because they fail for different reasons. These are the numbers of the
second version (23 Dec, later the same night).

| Test | Result |
|---|---|
| The "1" on real tracks with a clear answer, all sets | **399 of 403 right (99.0%)** |
| - 232 tracks used while building | 230. The app's present grid: 196 (84%); 15 of its 36 misses are a wrong tempo |
| - fresh set 1 (150 tracks, unseen by version 1 only) | 94 of the 95 with a clear answer |
| - **fresh set 2 (120 tracks, unseen by the final version)** | **75 of the 76 with a clear answer (98.7%)** |
| Of those, the ones marked `sure=True` | **379 of 379 right.** 24 are flagged, among them all 4 misses |
| **216 made-up tracks with exact answers, unseen by the final version**, half of them built to be confusing | **208 right (96.3%)**: 108 of 108 plain, 100 of 108 confusing. Within 0.9 ms when right |
| - marked `sure=True` | 192 of 195 right. The 3 misses are also counted at double speed (86 as 172), so their marker is on a bar line of that faster grid, just not the first one |
| - BPM on those | 192 exact to within 0.002; 20 at double, 3 at three quarters and 1 at half the true tempo |
| 36 real tracks with silence added in front (version 1) | Marker moved by exactly the silence: 36 of 36, within 0.2 ms |
| App's present marker against this one | Off by 8 ms in the middle case, by more than 20 ms on 25% of tracks |

Made-up tracks have a harsher mix of openings than real ones: a third start with a pickup of 1 to 3 beats.

### The steady tracks without a clear answer

The scores above leave out tracks where the sources conflict or are too weak for an answer: 76 of the first set, about 37 in fresh
set 1 and 32 in fresh set 2. They are the harder ones, so **on an arbitrary track the module is worse than 99%**. What can
be measured on the 76:

| Check | Clear answer | No clear answer |
|---|---|---|
| Marked `sure` | 220 of 232 | 50 of 76 |
| Sure, and the sound starts right on a beat: is that beat the "1"? | 174 of 179 (97%) | 19 of 21 (90%) |
| Two different starts cut off: is the same "1" found again? (tracks marked sure) | 149 of 152 | 97 of 100 |
| Same, when the cut version is marked sure too | 138 of 138 | 86 of 87 |
| Same, tracks marked not sure | 2 of 4 | 35 of 52 |

The second row is evidence of its own, but it can't reach 100%: some tracks really start with a pickup. A fair guess is 90 to
95% on the hard tracks marked sure, and about two in three on those marked not sure. The cut test shows that the answer is
stable, not that it is right.

Time: 1 to 4 s for most tracks on one cloud core, up to about 13 s when the sources disagree and it listens to the whole
track. Not timed on Martynas's Mac.

### How far to trust this

- **There is no outside answer key.** No free set of dance tracks with audio and hand-placed first bars was found. Most real
  answers are where independent sources agree (the large network over the whole track, plus where sections change or where
  the sound starts); the rest were judged by eye from pictures. The module uses the small version of the same network, so the
  two can share a mistake. The made-up tracks don't have this problem, but they are simpler than music.
- **The rules were adjusted on the first 232 tracks and the first 432 made-up ones.** Fresh set 2 and the last 216 made-up
  tracks were only run afterwards.
- Tracks with no single steady grid (live, ambient, drifting) give nothing or `steady=False`: 32, 18 and 9 in the three sets.

### What is still wrong

| Track | Problem | Flagged `sure=False`? |
|---|---|---|
| x137598 | half a bar off; the network changes its mind halfway | yes |
| x141952 | one beat off; ambient opening | yes |
| x071104 | half a bar off; the network is split | yes |
| x114559 (epsilon not, "space funk systems 199X") | found by Martynas's ear, 23 Dec: three tempos in one file, 108 BPM to about 90 s, 124 to about 176 s, then 96. The grid fits only the first part | was marked sure; **flagged since** |
| x113450 | one beat off; the network hears the "1" a beat late | yes |
| Blue Hawaii (Martynas's) | **Right**: Martynas confirmed by ear on 23 Dec that the "1" is at 0.00 s, not 0.90 s | yes, though the pick was right |
| made-up tracks | 2-beat pickups are the weak spot (5 of the 8 misses are pickups of 2 or 3 beats at half a bar off) | mostly |
| 9 of 648 made-up tracks with a broken kick | tempo heard at three quarters (129.75 for 173) | not always |

Clips with clicks for the first five: `/mnt/project-files/module-one-grid/listen/`. A is the module's answer, B the other one.
Each has the opening, a second of silence, then the middle. The high click is the "1".

**Tempo changes: flagged since 23 Dec, not gridded.** `steady` needs only 40% of the 16-beat stretches on the grid and `sure`
only 40% of the network's beats, so epsilon not passed with 11 of 24 stretches and 57%. Now `off_tempo()` also looks at the network's own tempo in
8 s stretches: 3 or more in a row that are over 3% off the grid's (half and double speed allowed) make the track `sure=False`.
It listens to the whole track only when a stretch heard so far is off. It misses changes that fall between the
10 s slices a minute apart, and changes under 3%. The limit was picked on 44 random tracks, then run on the rest:

| Test (`rescore.py`, `syn_big.py`) | Sure before | Sure now |
|---|---|---|
| 350 real tracks with a clear answer (all but the 53 that can't be downloaded) | 324, all right | 323, all right |
| 216 made-up tracks | 195, 192 right | 195, 192 right |

The one that changed, x115685, does change tempo (120 to 140 BPM near 3:00), though its first marker was right. The "1" itself is unaffected: `first` and
`bpm` are the same with and without the check. Run from the audio alone, 344 of the 350 are right; the scores above fed `grid.py`
saved network output, and two near-ties (x154922, x117286, both marked unsure) fall the other way without it.

**Test tracks that change tempo** (23 Dec; found by listening to 227 of the 228 test tracks without a clear answer from end to end, plus the
flags above; checked by whether the hits keep a grid at one tempo and not the other. None checked by ear yet but epsilon not):

| Track | What it does |
|---|---|
| x114559 epsilon not, "space funk systems 199X" | 108, 124 at 1:31, 96 at 3:01 |
| x058341 Immortal Beats, "Oh Wee" | 88 and 84 in turn, five changes: about 0:55, 1:19, 2:03, 2:25, 3:08 |
| x022457 Henry Homesweet, "Okiirobo Navigation System" | 150, 180 at about 2:14 |
| x129845 Boni Clyde, "Deal With My Swag" | 77.6, 83.5 at about 1:56 |
| x062671 Jahzzar, "Striped blue vinyl" | 70, 90 at about 0:25, 70 at about 4:40 |
| x115685 ZAIRE, "Las lluvias de Ranchipur" | 120, 140 at about 3:00 |
| x095711 The Kollaborator, "A Taste Of The Old Country" | 180 to about 2:35, slows, 168 from about 3:07 |
| x132439 Nihilore, "Support Me in This Moment..." | probably 110, 85.5 at about 2:40; quiet opening |
| x093519 (093520 to 093523 are the same file; listed as Moon Veil, but the file's own tags say Blue Prostitutes, "Fractured Cogs") | slows bit by bit, 205 to 185, 6:00 to 8:00: no step |
| x137051 S-B-J, "Be As Terror - Beast Error" | wanders between about 120 and 125: no step |

The network alone also reported false changes, mostly 3:2 readings (120 heard as 180), and x071804 (heard as 180, the hits keep 160).

**The trial detector on all 577 test tracks** (`points.py`, results in `points-all.jsonl`; 23 Dec; one file is broken):

- 350 tracks with a clear answer: 339 get one grid. ZAIRE's change is real. Three get a BPM step that looks false (x071104, x039804, x071507) and seven
  restart at the same BPM (not checked: some may be real edits).
- 226 other tracks: 13 get a BPM step, 7 of them the real ones above and 6 that look false (x131474, x131473, x039540, x009415, x132297, x071804); 10
  restart at the same BPM.
- **All 9 false-looking steps are simple ratios** (4:3 mostly, also 5:4 and 9:8): the same beat counted another way, not a new tempo. Next fix: for
  such a ratio, ask for proof that the old grid really stops fitting. Real steps can be simple ratios too (150 to 180 is 6:5).

### Second trial version (`points2.py`, 25 Dec)

Built overnight to fix three things: false changes at simple BPM ratios, giving up on a grid that comes back (Okiirobo, x022457), and
unchecked restarts at the same BPM. It follows the network's beats through the whole track and leaves a grid only when they contradict it;
the first version (`points.py`) judged by drum hits in 8 s windows.

**The test** (`joins.py`, `bench.py`): real tracks with a known grid, changed at known places. 160 to build with (dev), 160 kept apart (test; other artists).
"Right" is every change found within 60 ms on its "1", BPM within 0.3%, and nothing else found.

| Unseen half | first version | second version |
|---|---|---|
| tracks joined at a new tempo (40) | 11 right, 14 within a bar | 20 right, 26 within a bar |
| one track with a faster or slower part (40) | 22, 24 | 27, 29 |
| tempo that drifts: no change, and unsure (20) | 9 | 18 |
| 5 to 20 s covered, same grid after (20) | 18 | 19 |
| beats cut out, same BPM (40) | 1 | 0 |
| steady tracks (111) | 111 | 110 |
| real tracks with changes found, of all 577 | 34 | 10 |
| time for 6 tracks, without the network | 45 s | 5 s |

Dev half, all 160: 62 right (72 within a bar), then 84 (102). The settings were chosen on dev only, but one rule (beats must move with the hits) came from
looking at a steady track that is in the test half.

*This table is the state after round 3. Rounds 5 and 6 are below and are what `points2.py` does now.*

**A better beat network doesn't help** (`nets.py`, `NET=s30|big|both` for `bench.py`). Dev half, right within a bar of 160:

| Network | as is | after rounds 5 and 6 | seconds per minute of music, one core |
|---|---|---|---|
| today's small one, 10 s at a time | 102 | 105 | |
| the same, 30 s at a time | 91 | 93 | 2.6 |
| the large one (final0, 190 MB) | 94 | 97 | 4.7 |
| the last two averaged | 96 | 98 | 7.3 |

Tuning the settings for each network separately gave 86 right for today's, 83, 82 and 86. The settings were first made for today's network. Both others put epsilon not's 124 exactly on the measured 90.810.

**Rounds 5 and 6: the rules were the limit.** In about half of the missed changes, the beats and the hits both showed the new tempo and a rule threw it away. Fixed:
a track with little beat but one clear part is no longer flattened to one grid; simple ratios are matched more tightly (1.118 is not 9:8); fast hits on slow
counts are recognised; a stretch where the network loses the beat but the hits plainly keep a tempo known from the same track is filled in from the hits.

| | after round 3 | now |
|---|---|---|
| unseen half, right within a bar (exactly right) | 94 (84) | 103 (91) |
| the same without the 40 cuts | 94 of 120 | 103 of 120 |
| unseen steady tracks | 110 of 111 | 110 of 111 |
| real tracks with changes | 10 of 577 | 13 of 577 |
| time for 6 tracks, without the network | 5 s | 6 s |

The unseen half had been scored before, after round 3, but no setting was chosen on it. The three added tracks: x095711 (its real slowdown, 180 to 168.3), x009419 (72.5 to 100, not checked) and
x131474 (128 to 96, a 4:3 ratio, doubtful).

**Beats heard late** (25 Dec). On some kicks the network marks the beat 30 to 50 ms after the attack, more than the 35 ms allowed, so the tempo-change check
ignored most of the track. Each grid now allows for its own lateness when that is over 25 ms (`lag`). Four tracks with 24 made-up tempo changes: 17 right before, 21 now.
The general tests lose a little: 104 and 101 of 160 within a bar (105 and 103 before). One more real track gets a change (x105834, 180 to 140, not checked), so 14 of 577.

**Two faults found with that test** (25 Dec). (1) The exact fit sometimes put a grid more than 35 ms after the beats the network heard, which cannot be right, as the
network hears late, not early: it now moves to the attack just before the beat (`nudge`). (2) When the same BPM came back out of step after a long stretch
without a grid, the stretch was covered by the old grid and called sure: if beats and hits in it speak against both grids it is now anomalous (`broken`).
Late-beat test 22 of 24 (was 21), and the two left are marked anomalous, not wrong. General tests within a bar: 104 and 101 of 160, as before. All 577 real tracks: no change.
Marking such a stretch also when the grid comes back in step was tried and dropped: it put false anomalous parts in breakdowns (dev 101 of 160).

**Shifts at the same BPM** (26 Dec, asked for by Martynas). Two new rules in `points2.py`:

- *With a break:* when the BPM is exactly the same on both sides, the old grid lasts through the break, up to its last beat before the new "1", and only what is left
  is anomalous. x155134: 0.2 s (92.386 to 92.582), was 10 s. It stays anomalous when the BPM differs across it, or when for 14 s or more a beat is playing that fits neither
  side. Under 14 s, a part at another speed between two equal BPMs is covered by the old grid.
- *Without a break* (`shifted`, `recut`): the bar pattern of 12 bands (rises and levels) and of the downbeats is compared before and after every bar. A cut is believed
  when all three come back at the same other place in the bar, much more alike there than unmoved, and each side keeps still. This replaces "left out on purpose": a beat only heard
  elsewhere does not move the pattern, and drift moves it bit by bit.

| within a bar | before | now |
|---|---|---|
| cuts, dev and test | 2 and 0 of 40 | 28 and 26 of 40 |
| all changes, dev and test | 104 and 101 of 160 | 130 and 127 of 160 |

Steady, patched and drifting tests did not change (test half: 110 of 111, 19 of 20, 19 of 20). The limits were picked with the scores of both halves in view, so the test
half is slightly flattered. In 9 of 577 real tracks a shift is now marked that was not before; not yet checked by ear. Cost: about 0.5 s more per track.

**Still open.** Okiirobo's opening is anomalous, though its first 16 s run at 128.6 (the hits keep it at 0.6) and it is at 150 from about 24 s. Epsilon not's 124
starts a bar early because both grids fit that bar.

**The other tracks with changes**: x114559, x058341, x062671, x022457, x129845, x115685 (the known real ones), x131473 (170 to 195), and three restarts at the same BPM where
hits and beats both move by 20 to 80 ms (x056064, x137299, x155134). None confirmed by ear except epsilon not's.
Against hand measurements: Oh Wee's five changes are all exact. Okiirobo goes from 150 to 180 at 136.59 without a gap (measured: 150 holds to about 136.6), but its first 44 s
became anomalous. Epsilon not's 124 starts at 88.874, one bar before the measured 90.810, and ends at 175.003 instead of 175.973.

**What it can't do**
- **A cut by whole or half beats at the same BPM is missed**, on purpose. When it was reported, 46 of the 350 clear tracks got a false change
  against 11 before: the network often hears the "1" or the off-beat elsewhere for a while.
- **Tempo steps of 3:4, 2:3, 4:5 or 8:9** (120 to 90) need clear proof from the hits, so some real ones are missed.
- A tempo that lasts under 14 s, or has no clear beat, is missed or anomalous. A change is sometimes one bar early or late.

**Slow tracks at double speed** turned out not to be a problem on real tracks: of the 350 with a clear answer, 341 have the same BPM as the answer, 8 are at
half (160 to 180 counted as 80 to 90) and one at double (70.5, by the 78 BPM rule).

**Where it stopped.** Round 4 tried trusting the hits more, other costs and limits, and restarts after long gaps: at most 1 of 160 gained. More accuracy
was thought to need a better beat network; that turned out wrong, see above.

**Half or double speed.** 90 against 180 BPM is a matter of taste for some tracks. The rule: below 78 BPM is doubled (70 becomes
140); if the network marks only every other beat, the tempo is halved. The first marker is
the same either way, except after a pickup. The 83 BPM made-up track that comes out at 166 is **not fixed, on purpose**: 20 of
216 made-up tracks (true tempo 80 to 91) do this, because a slow four-to-the-floor beat with a clap on 2 and 4 is the same
pattern as drum & bass at double speed, and the network hears it so in both its beats and its bars. DJs also write it the
fast way: of 4,609 DJ grids, none is under 95 BPM and most are 170 to 180 (that set is mostly drum & bass). A "half/double" button would settle it.

## How it works

The steps are listed at the top of `grid.py`. The reasons:

- **Tempo from the whole track.** Slices a minute apart can't tell 125 from 126. The repetition of the onsets over the whole
  track can, to about 0.0005 BPM.
- **A tempo within 0.0015 of a whole number becomes that number.** Not more: several real tracks sit at 155.009, 128.019 or
  131.064 (a vinyl rip), and rounding those would drift by several ms over the track.
- **The marker sits on the attack.** The network marks beats 6 to 26 ms late. The peak of the average onset curve is a steady
  1.6 ms early on made-up drums, so 1.6 ms is added back (`LATE`).
- **The "1" from three sources**: the network's downbeats, the beats where the music changes for good, and the start of the
  sound. Weights are 1, 1 and 0.3. The start counted 0.45 at first; that pulled tracks with a 2-beat pickup half a bar off.
  On both real and made-up tracks the result barely changes for section weights from 0.8 to 1.3 and start weights from 0.15
  to 0.3 (`w.py`).
- **When the sources disagree it listens to the whole track** instead of one 10 s slice a minute. This fixed x009429.

### Mistakes found and fixed on the way

- The marker was **one or more bars late on 38 tracks** (Muk FM: 2.03 s, now 0.09 s): the bar was skipped if its first sound came a
  little after the bar line. Found with the made-up tracks.
- 9 tracks were counted at double speed (180 for 90).
- **Beats landing between the drum hits** (made-up tracks, 5 of 216, some marked sure): the position in the beat was the average
  of the network's beats, which off-beat hits pull sideways. It is now the spot most of them share.
- `sure` was too generous: the lead of the best beat must now be 0.4, not 0.3, and at least 40% of the network's beats must sit
  on the grid.
- An earlier tempo search picked odd ratios (198 for 132) on about 10 hard tracks.

## Tried or considered, and not used

- **The large network (final0) instead of the small one.** On the same slices it got 1 of the 232 wrong where the small one
  got 4 at that point (now 2). It is 190 MB instead of 9, several times slower, and part of the answer key
  comes from it, so the gain is overstated. Worth another look only if real errors turn up.
- **osu! beatmaps** (hand-timed grids): the audio is copyrighted and offered for research only.
- **Raveform, EDM-CUE**: no audio. EDM-CUE's metadata was used for the definition above.
- Rounding every tempo to a whole number: wrong on real tracks, see above.

## Test tracks

`licences.csv` lists the Free Music Archive tracks with artist, title and licence. Only licences that allow commercial use
were picked, at most 5 tracks an artist (2 or 8 in the fresh set). The audio is not in the repo. `x<number>` is the FMA track id;
`fma00` to `fma50` are the older 51 tracks (`/mnt/project-files/energy/test_tracks_fma/`, in name order); `own_...` are
Martynas's own files, which can't be shared.

`answers-by-eye.csv` holds the by-eye answers: `one` is the beat (0 to 3, counted from the first beat of the file) that is the
"1", empty where it can't be told; `sure` is 1 when the answer is clear. `answers.csv` has all of them, and `answers-fresh.csv` those of the
first fresh set, `answers-fresh2.csv` those of the second.

## Running it again

The scripts have fixed paths (`/home/user/work`, `/home/user/data`). In order:

| Script | What it does |
|---|---|
| `select_tracks.py`, `fetch.py` | pick the tracks and download each from the big FMA zip by byte range |
| `feats.py PART N` | decode, and run both networks over whole tracks (about 40 s a track and core; set `OMP_NUM_THREADS=1`) |
| `ship.py PART N OUT` | run `grid.py` on those saved network outputs (all 372 tracks in a minute on 4 cores) |
| `fetch_fresh.py`, `feats_fresh.py`, `sheet_fresh.py` | the same for the fresh set |
| `ref.py PART N OUT`, then `cons.py` | whole-track evidence; the tracks where the sources agree |
| `sheet.py` | the pictures used to judge the rest by eye |
| `final.py OUT` | the scores above |
| `app.py`, `appcmp.py` | the app's present grid on the same tracks |
| `synth.py`, `syn_e2e.py PART N` | made-up tracks |
| `shift.py PART N` | silence added, start cut off |
| `syn_big.py PART N FROM TO OUT`, `sb.py OUT` | the large made-up set (0 to 431 used while building, 432 to 647 unseen) |
| `cut2.py`, `nonet.py` | the checks on tracks without a clear answer |
| `clicks.py`, `clipmk.py` | the clips with clicks |
| `rescore.py PART N WORK OUT`, then `rescore.py OUT...` | downloads the 350 `x` tracks with a clear answer and scores `grid.py` on them from the audio; about 10 minutes on 4 cores |
| `points.py FILE...` | **trial** detector with tempo changes: prints the points of each file. Not in `pipeline/` |
| `points2.py` | **trial**, second version; needs `points.py`. Results in `points2-all.jsonl` |
| `joins.py PART N CACHE OUT`, `bench.py MODULE dev\|test CACHE OUT [show]` | makes the tempo-change tests and scores a version. CACHE holds, per track, `<id>.y.npy` (int16, 22,050 Hz), `<id>.npz` (`on`, `beat`, `down`) and one `grids.json` (first, bpm, sure, dur) |
| `nets.py PART N CACHE JOINS OUT dev test steady real` | hears the tests with the other beat networks (onnxruntime) |
| `auditions.py OUT WORK` | 10 random tracks with the metronome, from download to clip; no fixed paths |

`pipeline/grid.py` alone needs only what the app already ships: numpy, scipy, librosa, numba and the small network (MIT).

## Next steps

1. Martynas listens to 10 random tracks with the metronome (`auditions.py`).
2. On hold (Martynas, 23 Dec: architecture first, not the app). Put it in the app in place of `beatthis.downbeats` in `djg_fast.analyze_part`, raise `VERSIONS` in `runner.py`, and time it
   on the Mac. Phrases, harmony and the open PRs 18 and 19 all count bars, so they need a check at the same time.
3. Module two. Anomalies come back later, on top of this grid.
