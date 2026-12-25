# Version 12: the background, and the whole track, as 120-band captures

Version 11 (branch `claude/project-thread-why7ou`) with one addition, `spectrum.py`. Notes, drum hits and sounds are the same to the last digit.
Models: `../v10/models/`, put them beside the code.

The representation (format 0.5) has a new part, `spectrum`, with two layers on real time: `background`, what is left after all found notes and drum hits are taken out,
and `track`, everything that sounds. Each is 10 captures a second of 120 bands, one per semitone, 20 Hz to 20 kHz, in steps of 0.5 dB. Any split into fewer bands is
added up when reading (`levels`), never stored. `read(rep, 'background', start, end)` takes the start and end of a block. Reading needs only Python and takes under 0.1 s for a whole track.

Decided by Martynas (25 Dec 2026): 120 bands, undivided, 10 a second. Added on our proposal: the same for the whole track.

**Window**: 4096 samples (93 ms) up to 1 kHz, 2048 above. Longer windows separate low semitones better but smear kicks into the captures beside them: on lows up to 250 Hz the
typical error against filtered audio is 0.2 to 0.4 dB with 4096, 0.4 to 0.8 with 8192, 1 to 2 with 16384. So below about 200 Hz a tone spreads over neighbouring semitones. The exact pitch of bass notes is in the notes.

**Checked** on I Felt Love and Loos, split as an example at 250, 2,000 and 6,000 Hz against the really filtered audio: typical error 0.2 to 0.4 dB, 95% of captures within 2.5 dB in the lows and 1.5 dB above.
Size: I Felt Love (3.2 min) 482 KB for both layers, Loos (7 min) 915 KB, about 650 to 750 KB per 5 minutes.

The background is not only atmosphere: notes and hits that were missed, reverb, voices and what cancelling could not reach are in it too. In under 3% of its cells it is more than 1 dB above the track, a side effect of cancelling.
