# Rebuilding a track from its representation

23 Dec 2026. An experiment, separate from the app: turn a track into a JSON file of grid, drum sounds and hits, pitched sounds
and notes, and measured levels, then rebuild the track from that file alone with generic synthesis. No stem splitting.

Track: Steve Combs & Delta Is, "Theme K" (FMA 125566, CC Attribution).

| Script | What it does |
|---|---|
| `analyse.py` | audio -> representation. Needs `pipeline/grid.py` (module one, commit 236a32c) and Basic Pitch's `nmp.onnx` |
| `play.py` | representation -> audio. Reads only the JSON |
| `run_isolated.py` | runs `play.py` and refuses any other file |
| `compare.py` | scores a rebuild against its original; feeds nothing back |
| `made_up.py`, `score.py` | a made-up track with known answers, and how much of it the analyser finds |

Paths are fixed to `/home/user/w`, as in the other experiments.

## Results

- Theme K, one run after the representation was locked (sha256 d27f6dc2...): pitch content 0.895 (0.437 when misaligned),
  onsets 0.836 (-0.085 misaligned), loudness curve 0.879.
- Made-up track: kick 144/144, snare 64/64, hat 197/208 but 257 reported; bass 144/144, pad 84/96, lead 43/70;
  42 of 313 reported notes don't match a true one, many of them a held chord counted as restarted.
- Voigtmann, "Lowrider" (7:35, never seen before, one untuned run, sha256 daa653f5...): pitch content 0.770 (0.695 misaligned, so
  barely above chance), onsets 0.432 (-0.128 misaligned), loudness curve 0.334, mean band error 15.9 dB. Tempo 129 and C major match
  the file's own tags, and the beat is within 52 ms of the DJ software's grid marker. The audio is private and not kept here.
  The only change made for it was `on_disk()`: large arrays go to disk, because the run was out of memory. The made-up track gives
  a byte-identical representation before and after.

## Known problems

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
