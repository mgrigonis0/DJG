# Version 7, work in progress

Version 6 with our own note listener in place of Basic Pitch.

- `listener.py`, `listener.onnx`: the listener. 88 keys, 86 times a second: does a note start, does a note sound.
- `listener/`: its training, from zero. It learns from generated sound only: our own made-up tracks, and the notes (MIDI) of 305 CC0 songs played with generated sounds. No recording by anyone else is used for training.
- `training/cc0_songs.py`: makes that practice music. The recordings of 37 other CC0 songs are used for checking only.
- `training/prep.py`, `training/learn7.py`: train the step that throws out doubtful notes.

The model files for that last step are not here yet, so this folder does not run on its own. Version 6 is still the one to use.
