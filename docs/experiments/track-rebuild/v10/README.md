# Version 10: our own drum listener

Notes are found as in version 9. The drum search is new.

- **`drums.py`, `models/drum_listener.onnx`**: a small network (735,934 weights) hears the untouched mix and says 86 times a second whether a kick, a snare or clap, a closed hat,
  an open hat, a tom or other percussion is struck. It replaces `hits.py`, its four LightGBM models and the grouping of hits by shape.
  It is trained only on generated drums and generated music (`training/drums/`, `training/cc0_songs.py`). The songs below are used for checking only.
- **Kick and snare together**: one of them is easily heard as both. The less clear one must score 0.8, or be a snare that some kicks have and others clearly do not.
- **Drums that always fall together** (`levels`, `envelopes`): the shape of each drum is learned from all its hits, with what the others explain taken off.
- **Kick times** (`aligned`): kicks are lined up by their own wave. Version 9 wrote those of I Felt Love about 8 ms late.

Put the models of `models/` beside the code to run it. The note listeners are those of version 9.

37 CC0 songs with known notes, 21 of them with written drums. Per kind only songs that have that kind written. The bars and the kick and snare rule were chosen on these same songs,
so their gain is a little flattering. The first figure is for one half of the songs, the second for the other half.

| | Version 9 | Version 10 |
|---|---|---|
| kick written as a kick | 69 / 58% | 72 / 78% |
| written kicks with no kick there | 14 / 6% | 20 / 14% |
| snare written as a snare | 40 / 34% | 85 / 85% |
| written snares with no snare there | 61 / 62% | 24 / 26% |
| hats and cymbals written as such | 9 / 34% | 84 / 81% |
| written hats and cymbals with none there | 27 / 1% | 29 / 27% |
| any drum there, snare moments | 68% | 92% |
| any drum there, kick moments | 84% | 91% |
| written hits with no drum there | 5.3% | 6.2% |
| notes found, any octave | 81% | 81% |
| written notes that are wrong | 7.5% | 7.4% |

Known weak spots: toms are never written as toms on these songs (62% get some other name), other percussion hardly ever. Practice bass that must not be heard as a kick did not lower the wrong kicks.

I Felt Love: 964 notes, 1,285 drum hits (825 in version 9), sound left -8.5 dB (-9.0). Loos: 3,459 notes, 5,789 drum hits (3,526), sound left -12.2 dB (-12.9).

Trained weights of the drum listener: `training/drums/d2.pt`. Order of work there: `kits.py` and `lows.py` make the practice sound, `train.py` trains, `per.py` and `bars.py` measure, `export.py` writes the model.
