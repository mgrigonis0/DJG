# Version 13: vocals

Version 12 with one addition, `vocals.py`, and our own voice listener, `models/voice_listener.onnx` (1.5 million weights, 6.4 MB). The other three models are those of
version 10: put `../v10/models/*` into `models/`. Notes and drum hits are the same as in version 12.

The representation (format 0.6) has two changes:

- `vocals`: a list of `{time, length, pitches}`. `time` and `length` are in seconds of the recording. `pitches` holds only the pitches that stay still, each `{time, held, pitch, note}`.
  A vocal whose pitch slides or wanders all the time has an empty list.
- A note that is the voice itself has the sound `voice`, so it is no longer counted as an instrument.

**What it learned from** (`training/voice`): 2,560 short speech recordings in 16 languages from Mozilla Common Voice 22 (CC0), turned into singing with pyworld (MIT) and laid over our own generated music, plus
generated instruments that slide and tremble like a singer but are none. No song was used for training. The body of the network starts from our own note listener.

**Three things that had to be right in the practice material**, each found by changing a real singer until the network heard them:

1. No hiss between the tones of a voice. It was left over from the speech recordings, and the network listened for it instead of for the voice.
2. The voice in tune with the music under it. Laid over in a random key, a voice stands out because it clashes, and a singer in the right key was missed.
3. Enough high voices.

More training made it better on practice voices and worse on the real singer, so an early stage (500 steps after change 2) is used. It was picked by its result on the check songs below, so expect somewhat less on other songs.

**Checked** on recordings it never learned from:

| | |
|---|---|
| Real song in a full mix (CC0, singer known from a separate recording) | 54% of the sung time marked, 1.1% of the rest marked wrongly |
| Real vocal over 13 real songs without a singer | 58% marked |
| 37 real songs without a singer | a vocal invented in 2 of them, 0.7% of all time |
| Pitches written down, full mix | 80% the right note, 6% the right note in another octave |
| Pitches written down, voice alone | 99% the right note |

So a marked vocal is nearly always one, but quiet singing inside a dense mix is still missed.
