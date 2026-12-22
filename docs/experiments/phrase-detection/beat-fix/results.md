# Beat detection fixes before the grid (experiment, not in PR 19)

Scripts: fix.py monkeypatches pipeline/beatthis.py `downbeats()`; run2.py runs djg_fast with it. Grid = PR 19 code.

## Causes
- **Bars of 1-3 beats**: the Beat This downbeat pass lets bar 1 change phase mid-track; djg_fast cuts the bar short there.
  Two sources: (a) wrong tempo (the bar-1 guess drifts and gets corrected one beat at a time) and (b) single phase
  changes the network decides on (often by 2 beats = half a bar).
- **Tempo 3:2 / 5:4 off**: librosa's tracker locks onto 2/3 (or 4/5) of the tempo; the network-beat grid fit only searches
  +-0.6% around librosa's tempo, finds nothing (|Z| < .5) and librosa's tempo is kept.
- **Tempo 0.8% off** (125 vs 126): slices one minute apart can't tell tempos 1 BPM apart; librosa's guess was just
  outside the search range.

## Reference BPM list checked against the network's beats (whole track)
Reference wrong on: Nothing Like Captain Crunch (111, not 152), Profi 70s (113, not 152), Flow 4 Ever (119, not 161),
Pouca Roupa (155, not 103); Soveja is half-time (94 vs 185, fine). Most others are 1-3 BPM off in the list; ours fit.
Our errors: Caught In The Beat (106.8 -> 160), Unexpected Little Happenings (84 -> 126), Osso (103.5 -> 155),
Seguro (103.4 -> 155), own Skee Mask Muk FM (99.3 -> 124), Calm The F Down (125.0 -> 126.0).

## Fixes (no extra network listening; cost negligible)
1. If the grid fit near librosa's tempo fails, try librosa's tempo x 3/2, 2/3, 5/4, 4/5, 4/3, 3/4; keep the best if |Z| >= .5.
2. If bar 1 changes 2+ times, all by +1 beat or all by -1, try tempo +-1/+-2 BPM; keep it if bar 1 then changes at most once.
Tried and dropped: an extra slice 20 s in with a wider tempo search (broke 3-4 other tracks); picking among tempo aliases
by slice agreement (broke Blue Hawaii and 2 test tracks).

## Result on 65 tracks
- 59 unchanged (identical bars). Confirmed spots survive: Jam El Mar 5:07-5:11, Miss Kittin 3:40-3:43,
  BMX Hero 0:54 and 1:49, Citylife 3:27-3:31.
- 6 changed: all 6 tempos now match the network's whole-track beats.
  - Caught In The Beat: fake restart at 2:10 gone, short bars gone, strong changes on grid 60% -> 73%.
  - Unexpected Little Happenings: on grid 30% -> 70%.
  - Osso: short bars gone, on grid 60% -> 100%; restarts now at 0:14 (4 beats) and 2:01 (8 beats).
  - Calm The F Down: 4 short bars gone, grid unchanged.
  - Seguro: on grid 67% -> 60% (on the 8-count 78% -> 90%).
  - Skee Mask (own): 124 BPM now; on grid 80% -> 73% (on 8-count 80% -> 82%).
- Not fixed: Our Ego (drift + a 2-beat change, rule too strict), single half-bar phase changes on 5 test tracks
  and 5 own tracks (Blue Hawaii, Masarima, Mutsumi, Plattenlieferant, Enzo), Professor Kliq and My Luck (no grid fit).
