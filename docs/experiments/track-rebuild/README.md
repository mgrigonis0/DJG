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

## Known problems

- The analyser was developed while looking at both tracks, so these scores are optimistic for a new track.
- Held notes are sometimes split; sounds sharing pitches get mixed up when notes are grouped.
- The level of fast-fading notes is extrapolated from their fall and is probably too high.
- The vocal check has never been tested on a track with vocals.
- The rebuild has much higher peaks than the original, so it comes out about 11 dB quieter once it fits without clipping.
