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
| `made_up.py`, `score.py` | a made-up track with known answers, and how much of it the analyser finds |

Paths are fixed to `/home/user/w`, as in the other experiments.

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
