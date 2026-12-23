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

BPM, timing and which beat is the "1" are scored apart, because they fail for different reasons.

| Test | Result |
|---|---|
| The "1", 232 real tracks with a clear answer | **229 right (98.7%)**. The app's present grid, given the same tracks: 196 (84%); 15 of its 36 misses are a wrong tempo |
| Same, by group | dev 110 of 111, held out 66 of 68, old 51-track set 44 of 44, Martynas's 9 of 9 |
| **The "1", 150 fresh tracks**, picked and run after the code was finished, nothing changed since | 95 have a clear answer: **94 right (98.9%)**. The miss (x071104, half a bar) is flagged `sure=False` |
| All 327 together, only where the module says `sure=True` | 314 of 315 right. The other 12 are flagged for a listen, 3 of them wrong |
| 36 made-up tracks with an exactly known grid, 9 kinds of opening | First marker right on 35, all 35 within 0.8 ms. BPM within 0.002 on 35; one (83 BPM) came out at double, 166, with the right first marker |
| 36 real tracks with silence added in front | Marker moved by exactly the silence: 36 of 36, within 0.2 ms |
| Same 36 with the start cut off in mid-bar | The same "1" found again: 36 of 36, within 0.2 ms (1.5 ms on one that also switched between 82.5 and 165 BPM) |
| App's present marker against this one | Off by 8 ms in the middle case, by more than 20 ms on 25% of tracks |

Time: 1 to 4 s for most tracks on one cloud core, up to about 13 s when the sources disagree and it listens to the whole
track. Not timed on Martynas's Mac.

### How far to trust the 98.7%

- **There is no outside answer key.** No free set of dance tracks with audio and hand-placed first bars was found. For 190 of
  the 232 the answer is where independent sources agree (the large network over the whole track, plus where sections change
  or where the sound starts). The other 42 were judged by eye from pictures. The module uses the small version of the same
  network, so the two can share a mistake.
- **The rules were adjusted while looking at the 232 tracks**, held-out ones included. That is why the fresh set exists: 90
  tracks by artists not used before (46 of 47 right) and 60 more dance tracks by known artists (48 of 48). The other 55
  fresh tracks have no steady grid (18) or no clear answer (37), and are not scored.
- 68 more tracks have a steady grid and no conflict, but too little evidence to call the answer certain. They are not scored.
- 32 tracks have no single steady grid (live, ambient, drifting). The module returns nothing or `steady=False` for all of them.
- 10 more have a doubtful answer; the module disagrees with the doubtful answer on 2 (Blue Hawaii, x131474).

### What is still wrong

| Track | Problem | Flagged `sure=False`? |
|---|---|---|
| x137598 | half a bar off; the network changes its mind halfway | no |
| x141952 | one beat off; ambient opening | yes |
| x154922 | 3-beat pickup taken as the first bar | yes |
| x071104 | half a bar off; the network is split (fresh set) | yes |
| Blue Hawaii (Martynas's) | "1" at 0.00 s or at 0.90 s; the file seems to start in mid-bar | no, needs an ear |

**Half or double speed.** 90 against 180 BPM is a matter of taste for some tracks. The rule: below 78 BPM is doubled (70 becomes
140); if the network marks only every other beat, the tempo is halved. The first marker is the same either way.

## How it works

The steps are listed at the top of `grid.py`. The reasons:

- **Tempo from the whole track.** Slices a minute apart can't tell 125 from 126. The repetition of the onsets over the whole
  track can, to about 0.0005 BPM.
- **A tempo within 0.0015 of a whole number becomes that number.** Not more: several real tracks sit at 155.009, 128.019 or
  131.064 (a vinyl rip), and rounding those would drift by several ms over the track.
- **The marker sits on the attack.** The network marks beats 6 to 26 ms late. The peak of the average onset curve is a steady
  1.6 ms early on made-up drums, so 1.6 ms is added back (`LATE`).
- **The "1" from three sources**: the network's downbeats, the beats where the music changes for good, and the start of the
  sound. Weights are 1, 0.8 and 0.45. They hardly matter: anything from 0.4 to 1.3 and 0.3 to 0.8 changes at most 2 or 3
  tracks, so they were not tuned further.
- **When the sources disagree it listens to the whole track** instead of one 10 s slice a minute. This fixed x009429.

### Mistakes found and fixed on the way

- The marker was **one or more bars late on 38 tracks** (Muk FM: 2.03 s, now 0.09 s): the bar was skipped if its first sound came a
  little after the bar line. Found with the made-up tracks.
- 9 tracks were counted at double speed (180 for 90).
- An earlier tempo search picked odd ratios (198 for 132) on about 10 hard tracks.

## Tried or considered, and not used

- **The large network (final0) instead of the small one.** On the same slices it gets 1 clear track wrong where the small one
  got 4 before the fixes, and 3 after. It is 190 MB instead of 9, several times slower, and part of the answer key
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
fresh set.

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

`pipeline/grid.py` alone needs only what the app already ships: numpy, scipy, librosa, numba and the small network (MIT).

## Next steps

1. Martynas listens to Blue Hawaii (and any track of theirs where the marker looks wrong).
2. Put it in the app in place of `beatthis.downbeats` in `djg_fast.analyze_part`, raise `VERSIONS` in `runner.py`, and time it
   on the Mac. Phrases, harmony and the open PRs 18 and 19 all count bars, so they need a check at the same time.
3. Module two. Anomalies come back later, on top of this grid.
