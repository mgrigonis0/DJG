# Clean loops, first try (25 Dec 2026)

Finds 8 and 16 beat loops for transitions. Asked for by Martynas; not part of the app or of the rich representation.

- **The audio decides**, the grid (`points2.py`, module one) only says where the beats are. Martynas: the representation can miss things.
- Every beat can be a start, beat 1 is preferred (3 points of about 100). Only starts after 40% of the track, since the loops are for mixing out.
- `loops.py` scores each loop: the 4 beats after it against its first 4, the beat before its end against the beat before its start, the moment of the jump,
  sounds cut at the edges, one-off sounds, and how level the loop stays.
- `voc.py` separates the voice round the best ones (HT-Demucs FT vocals, ONNX, only used here as a check; it needs about 8 GB), `vscore.py` looks for a voice cut at the jump.
- `pick.py` takes three of each length that differ in place and sound. `render.py` cuts them 5 ms before the beat with a 4 ms crossfade.

The weights are first guesses, not tuned to anyone's ear. Below 70 is marked "less clean". A vocal phrase left unfinished without being cut is not detected.
The scripts use fixed relative paths: `tr/` (wav), `an/` (results), `site/` (page), `dm/v.onnx` (voice model), `names` (one track a line).
