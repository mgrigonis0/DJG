# Rebuilding a track from its representation

23 Dec 2026. An experiment, separate from the app: turn a track into a JSON file of grid, drum sounds and hits, pitched sounds
and notes, then rebuild the track from that file alone with generic synthesis. No stem splitting.

Track: Steve Combs & Delta Is, "Theme K" (FMA 125566, CC Attribution).

| Script | What it does |
|---|---|
| `grid_out.py` | audio -> grid.json. Needs `pipeline/grid.py` (module one, commit 236a32c) |
| `analyse.py` | audio + grid.json -> representation. Needs Basic Pitch's `nmp.onnx` |
| `play.py` | representation -> audio. Reads only the JSON |
| `run_isolated.py` | runs `play.py` and refuses any other file |
| `compare.py` | scores a rebuild against its original; feeds nothing back |
| `cancel.py`, `lines.py`, `settle.py` | used by `analyse.py` |
| `made_up.py`, `score.py` | a made-up track with known answers, and how much of it the analyser finds |

Paths are fixed to `/home/user/w`, as in the other experiments.

## Version 5 was withdrawn. Version 4 is the current one

The trained models of version 5 learned from mshoxxDB songs, whose licence is non-commercial (CC BY-NC-SA 4.0). All of them, and everything they
produced, were deleted. Its code is kept in `v5/` and does not run without models. Any new model may only learn from tracks we generate ourselves.
The material prepared for training must be made again too, because the deleted drum model took part in it. The scores below are those of the deleted
models. The test songs came from the same collection as the training songs, which favours version 5.

## Version 5: notes and drums judged by trained models

Hand-made checks are replaced by small LightGBM models that learned from tracks with known notes. `weigh.py` measures every place where a note
could start, `notes.py` asks the model twice (alone, then knowing the neighbours), `pick.py` chooses, `holds.py` reads the length, `hits.py` finds
drum hits and kicks. The scripts that prepared the material, trained and scored are in `v5/training/` (paths are those of the work folder).

A mistake present since version 2 is fixed: the "note" and "start" outputs of Basic Pitch were told apart by their sums, which swapped them on many tracks.

Scored once with the final settings on 8 mshoxxDB songs never used for training or choices, one minute each. The kick family rule was changed after a
first look at these songs, because of I Felt Love, and not tuned on them:

| | Version 4 | Version 5 |
|---|---|---|
| note starts heard, by name | 41% | 62% |
| note starts heard, exact octave | 14% | 26% |
| written notes with no such start | 25.7% | 8.9% |
| written notes whose name is not sounding | 6.1% | 1.4% |
| drum hits caught | 68% | 81% |
| written hits with no drum there | 7.6% | 6.8% |
| kicks caught | 70% | 76% |
| written kicks with no kick there | 5.9% | 14.0% |
| made-up house track, starts heard / no such start | 76% / 13.6% | 94% / 2.9% |
| time, that track (63 s) | 53 s | 59 s |

Step back: on the two real house tracks without known notes, version 5 writes fewer notes (I Felt Love 1,014 to 760, Loos 782 to 424) and cancels less
(clips: 12.5 to 6.7 dB and 9.2 to 6.6 dB). How many of the missing notes were real is not known.

Tried and left out: averaging models, a fine look at the gap between repeated notes, listening again after cancelling, more training songs (worse on house),
a lower threshold for bass (7 to 10% false starts, nothing more found), the drum-body filter. Most missed notes are the same key struck again at once.

## Version 4 (format 0.3): glides left out, missed notes

- Glides are cancelled along their path but never written down: no note, no path, no mark (`settle.py`). Only settled pitches become
  notes, vibrato stays one note, in both note finders. Passing notes written down on `made_glide.py`: track g (developed on) 39 -> 6,
  track h (kept aside) 34 -> 4. Settled notes kept: 40 -> 48 and 40 -> 47 of 50. Slides in g: 3 of 10 settled bass-slide notes found (5 before).
- Bass: the hat's shape had learned the bass that always plays with it, and the kick's cancelling could stretch to swallow a bass note.
  Drums other than kick and tom now touch nothing below 130 Hz, and a kick takes at most twice its usual power there.
- The note network listens a second time with the bass cancelled.
- A faint or rejected note is accepted only if two of its lowest five partials start with it and nothing else explains them. Low notes
  with nothing of their own are not written down, but their sound is still cancelled.

One run each, alone, on 4 cores. Notes on made-up track f (394 notes, kept out of the tuning, but looked at before the last two choices):

| Step (added up) | Found | Invented | Bass /128 | Hidden /56 | f | I Felt Love 0:30-0:45 | Loos 1:20-1:40 |
|---|---|---|---|---|---|---|---|
| Version 3 | 269 | 17 | 109 | 8 | 37 s | 12.1 dB, 140 s | 8.6 dB, 264 s |
| + glides not written down (`STEP=0`) | 270 | 17 | 110 | 8 | 43 s | 12.1, 145 s | |
| + bass (`STEP=1`) | 271 | 13 | 118 | 3 | 39 s | 13.0, 154 s | |
| + second listen (`STEP=2`) | 289 | 27 | 118 | 14 | 58 s | 13.0, 220 s | |
| + proof by own partials (`STEP=3`, default) | 289 | 4 | 115 | 5 | 54 s | 12.5, 212 s | 9.2, 436 s |
| + repeats (`STEP=4`, left out) | 286 | 6 | 115 | 5 | 55 s | 12.3, 220 s | |
| + lower threshold (`STEP=4 FAINT=.18,.35`, left out) | 290 | 49 | 115 | 10 | 59 s | 12.4, 238 s | |

`tried_hidden_notes.py` searches without the network for notes that recur bar after bar: at its best setting 11 real ones for 43 false ones over four tracks, left out.

Weak spots: hidden chord notes are not solved (5 of 56). In them most partials sit under a louder chord. I Felt Love goes from 1,802 to
1,014 notes and Loos from 814 to 782; there is no truth to say how many of those were false. The true background still loses 2.4 dB.

## Version 3: cleaner cancelling

The version 3 scripts are in `v3/`. `analyse.py` uses `cancel.py` (each drum hit and note followed over time) and `lines.py` (held or gliding pitches, and leftover
overtones of sounds already found). `ROUNDS=2` or more searches again in what is left; the default is 1 because more hardly pays.
`made_with_background.py` makes tracks with a known background, `judge.py` scores against them, `left.py` measures a real clip,
`time_stages.py` timed version 2. Version 2's analyser is in `v2/`. `play.py` still ignores the new `path` of gliding notes.

dB taken out, and seconds for the whole track on 4 cores (one run each, alone):

| Step (added up) | I Felt Love 0:30-0:45 | Loos 1:20-1:40 | Made-up track e, sounds only | Notes found | Invented |
|---|---|---|---|---|---|
| Version 2 | 5.4, 102 s | 3.4, 233 s | 9.7, 32 s | 274/394 | 27 |
| Better cancelling | 10.1, 124 s | 6.9, 265 s | 12.8, 38 s | 272 | 21 |
| + gliding pitches | 10.4, 138 s | 7.1, 295 s | 13.0, 42 s | 272 | 21 |
| + leftover overtones | 12.1, 145 s | 8.6, 311 s | 14.6, 44 s | 272 | 21 |
| + second search | 12.4, 283 s | 8.7, 596 s | 14.8, 83 s | 273 | 28 |
| + third search | 12.4, 411 s | 8.7, 861 s | 14.8, 114 s | 273 | 29 |

Track c was used for tuning, d partly, e not. All three share one recipe, so real tracks will differ.
Weak spots: on e the true background loses 2.2 dB where it is the loudest thing (0.6 before), bass found falls from 121 to 109 of 128, only
7 of 56 hidden quiet notes are found (5 before), and the leftover-overtone step can remove a quiet note that was never listed. In Loos
the low end below 120 Hz is 15 dB down, 19 dB in version 2. Lowrider and Theme K have not been rerun with version 3.

## Version 2 (format 0.2)

The scripts here are version 2; `v1/` holds the first version, which the older results below belong to. `made_up.py` still reads `v1/made_up.py`.

- The grid comes from the grid module's own output (`grid_out.py` -> grid.json) and is copied unchanged.
- The file holds only: duration, grid, drum sounds and hits, pitched sounds, and notes (time and length held in seconds, attack where it
  could be measured, pitch, level, sure or not). No stereo, key, sections, roles, per-bar or whole-track values, and no vocals, since there
  is no tested vocal detector. The player no longer balances anything afterwards.
- A drum is dropped as a copy of the kick only if it lands with the kick. A group whose hits come at two clear levels becomes two sounds.
- A note at the kick's pitch stays if there is clearly more there than the kick's quietest hits show.
- `analyse.py ... --background prefix` writes the track with every found drum and note cancelled; `leftover.py` measures what is left.

| One locked run each | Pitch (misaligned) | Onsets | Loudness | Band error |
|---|---|---|---|---|
| Theme K, v1 -> v2 | 0.895 -> 0.918 (0.434) | 0.836 -> 0.843 | 0.879 -> 0.892 | 5.7 -> 7.4 dB |
| Lowrider, v1 -> v2 | 0.770 -> 0.824 (0.753) | 0.432 -> 0.706 | 0.334 -> 0.543 | 15.9 -> 14.7 dB |

Still wrong in v2: cancelling is approximate (made-up tracks drop by only 10.2 and 8.6 dB, where nothing should be left); Lowrider has 266
clear hits without a sound, and 38-55% of its notes start on a drum hit (28% by chance); nearly all its notes are unsure; slow-attack
notes on the made-up track are placed about 30 ms late.

## Version 1 results

- Theme K, one run after the representation was locked (sha256 d27f6dc2...): pitch content 0.895 (0.437 when misaligned),
  onsets 0.836 (-0.085 misaligned), loudness curve 0.879.
- Made-up track: kick 144/144, snare 64/64, hat 197/208 but 257 reported; bass 144/144, pad 84/96, lead 43/70;
  42 of 313 reported notes don't match a true one, many of them a held chord counted as restarted.
- Voigtmann, "Lowrider" (7:35, never seen before, one untuned run, sha256 daa653f5...): pitch content 0.770 (0.695 misaligned, so
  barely above chance), onsets 0.432 (-0.128 misaligned), loudness curve 0.334, mean band error 15.9 dB. Tempo 129 and C major match
  the file's own tags, and the beat is within 52 ms of the DJ software's grid marker. The audio is private and not kept here.
  The only change made for it was `on_disk()`: large arrays go to disk, because the run was out of memory. The made-up track gives
  a byte-identical representation before and after.

## Version 1 known problems

- Lowrider lost a whole drum sound (1,085 hits, strongest on beats 2 and 4): it was named "kick", and the kick-leak rule drops
  anything with that name, although only 3% of its hits coincide with kicks.
- Lowrider lost 2,828 of 4,099 accepted notes to the rule that removes drum bodies near the kick's pitch, probably including much of
  the bass.
- Key is marked sure even when nearly all notes are unsure.

- The analyser was developed while looking at Theme K and the made-up track, so their scores are optimistic for a new track.
- Held notes are sometimes split; sounds sharing pitches get mixed up when notes are grouped.
- The level of fast-fading notes is extrapolated from their fall and is probably too high.
- The vocal check has never been tested on a track with vocals.
- The rebuild has much higher peaks than the original, so it comes out about 11 dB quieter once it fits without clipping.
