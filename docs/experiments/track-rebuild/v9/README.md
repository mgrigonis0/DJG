# Version 9: fewer invented notes, more real ones

Version 8 (see `../v8/README.md`) with two changes in how notes are found.

- A start is now checked in the sound itself (`notes.py`, `wanted`): on a key that was silent and whose overtones jump up by 8 dB or more, a doubtful start is accepted (0.66). On a key that already sounds and hardly rises, the bar is higher (0.80, bass 0.78). Everything else keeps 0.76.
- `models/listener_2.onnx` is a new training (`listener/a7e2.pt`, two thirds into run a7) with 3 more hours of generated music in which keys are struck again while they still sound (`training/cc0_songs.py`, tracks 7000 and up).

| 37 songs, out of 100 | Version 8 | Version 9 |
|---|---|---|
| all notes found, any octave | 79 | 81 |
| all notes found, exact key | 64 | 67 |
| written notes with no such start, any octave | 8.1 | 7.5 |
| bass found, any octave | 82 | 83 |
| written bass with no such start | 9.4 | 9.6 |

The bars were chosen on these songs, so the numbers are slightly flattering; both halves of the songs agree. Most of the gain comes from the check, about 1 point from the 2 hours of training. Notes struck again without a gap are still missed 38% of the time (39% before).

**Tried and dropped.** Listening several times with a small shift in time or key (nothing gained). A model that judges doubtful starts, learned on generated tracks (worse on half of the real songs).

**Whole tracks.** I Felt Love: 967 notes, sound left -9.0 dB. Loos: 3,507 notes, 720 of them bass, sound left -12.9 dB.

**Drums, measured for the first time** (`listener/drums.py`) on the 21 songs with written drums: any hit there for 84% of kicks, 68% of snares, 38% of toms, 91% of closed hats.
