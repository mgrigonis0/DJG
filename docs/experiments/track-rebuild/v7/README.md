# Version 7: our own note listener

Basic Pitch and the models that judged its notes are gone. Two small networks of our own (`models/listener_1.onnx`, `models/listener_2.onnx`, 6 MB together) hear the untouched mix,
and a start that is clear enough becomes a note. Put the files in `models/` beside the code to run it. Drums and cancelling are the same as in version 6.

- `listener.py`: 88 keys, 86 times a second: does a note start, does a note sound. `notes.py`: from that to notes with a length.
- `listener/`: training from zero (`net.py`, `train.py`, `front.py`, `prep.py`), scoring, and the trained weights (`a2.pt`, `a5.pt`).
- `training/cc0_songs.py`: makes the practice music.

**What it learned from.** Generated sound only, about 20 hours: our own made-up tracks, the notes (MIDI) of 305 CC0 songs by one author played with generated sounds, and made-up arrangements.
No recording by anyone else is used for training. The recordings of 37 other CC0 songs (17 authors) are for checking only.

**Timing of the check songs.** Their sound starts 24 to 69 ms after the written notes. `lag.py` measures that from sudden loudness rises, without any listener, and `shift.py` corrects the truth.

| 37 songs, out of 100 | Version 6 | Version 7 |
|---|---|---|
| real note starts found, exact key | 48 | 62 |
| real note starts found, any octave | 73 | 78 |
| written notes with no such start, exact key | 22.8 | 20.5 |
| written notes with no such start, any octave | 10.8 | 8.1 |
| typical error of the length | 42 ms | 18 ms |

The bar for a clear start (0.78) was chosen on these same songs, so the numbers are slightly flattering. Some recordings hold notes that their MIDI lacks, so part of "wrong" is really there.

**Trainings** (starts found on 18 of the songs, balanced score on the exact key; Basic Pitch alone 59): 73.6, 74.3, 74.5 (bigger network), 77.0 (arrangements with whole chords struck again, power chords, layers;
stopped early), 77.4 at the end of the fifth, 78.4 a third of the way in. Different music helped, a bigger network and more of the same did not.

**Tried and dropped.** Listening after the drums are taken out, and a trained judge for doubtful notes: both worse than the listener on the untouched mix. A lower bar for bass notes: mostly invented notes.

**Whole tracks, true notes not known.** I Felt Love: 640 to 878 notes, sound left -6.9 to -8.7 dB. Loos: 2,364 to 3,081 notes, sound left -10.8 to -9.3 dB, because fewer bass notes are written.
Notes near a sixteenth of the grid: I Felt Love 69% to 88%, Loos 80% to 97%.
