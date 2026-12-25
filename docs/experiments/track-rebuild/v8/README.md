# Version 8: steadier notes, more bass

Same program as version 7 (see `../v7/README.md`), with one newly trained listener and three changes to what is written down. Put the files in `models/` beside the code to run it.

- `models/listener_2.onnx` is a new training (`listener/a6.pt`), 22.9 hours of generated sound. New in it: about 3 hours with low sustained basses, bass notes struck again without a gap, octave patterns,
  and voice-like lines whose slides are heard but not labelled as notes (`training/cc0_songs.py`, tracks 6000 and up). No recording by anyone else is used for training.
- The bar for a clear start is 0.76 (was 0.78), chosen on the same 37 songs, so the numbers are slightly flattering.
- `settle.unstable`: a short sound above the bass that wavers, slides, or only crosses a key on its way past it is taken out of the sound but not written. Only steadiness counts, never the key of the track.
- Leftover pitch lines are still taken out, but no longer written as notes: 13 of the 70 on the 37 songs were real (`listener/late.py`).

| 37 songs, out of 100 | Version 7 | Version 8 |
|---|---|---|
| bass (under C3) found, any octave | 79 | 82 |
| bass found, exact key | 63 | 66 |
| written bass with no such start, any octave | 9.6 | 9.4 |
| all notes found, any octave | 78 | 79 |
| all notes found, exact key | 62 | 64 |
| all written notes with no such start, any octave | 8.1 | 8.1 |
| typical error of the length | 18 ms | 16 ms |

Measured with `listener/tot3.py` before the last two small changes (the slide that crosses a key, and the leftover lines).

**Whole tracks, true notes not known.** I Felt Love: 878 to 845 notes, bass 476 to 490, sound left -8.7 to -8.6 dB. Loos: 3,082 to 3,061 notes, bass 403 to 501, sound left -9.3 to -10.4 dB.

**What is still missed** (`listener/amiss.py`, `listener/audible.py`): 41% of the misses are notes struck again without a gap. About 70% of those do leave a rise in the recording.
