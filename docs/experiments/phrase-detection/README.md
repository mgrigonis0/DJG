# Phrase detection rework (20 Dec 2026)

Scripts used to test `phrase_starts()` (app/backend/djg_backend/analysis/postprocess.py, PR 14) against score.py's `segment()`.

- `run_raw.py` analyses the 51 free test tracks (energy/test_tracks_fma) up to bars + per-bar features + waveform bands.
- `evalph.py` volume yardstick: bars where a lo/mid/high waveform band's level differs by 3 dB+ between the 4 bars
  before and after (5 dB+ = strong), leaving out fades from/into silence at the track ends.
- `eval3.py` adds a harmony yardstick (4-bar chroma similarity under .95) and marks in the last 3 bars.
- `seg3.py` the prototype of clear + subtle marks; `render.py` draws marks on the waveform.
- `examples/` before/after on 5 tracks (cyan ticks = visible changes; dashed white = subtle marks).

Round 2 results (all 51 tracks, old -> new): clear marks on a visible change 54% -> 77%, strong changes marked 58% -> 73%,
harmony changes marked 49% -> 50% (clear + subtle), marks under 8 bars apart 17 -> 0, marks in the last 3 bars 20 -> 1.
Both halves of the tracks agree. Needs numba < 0.68 here (0.68.1 segfaults in librosa's beat tracker).
