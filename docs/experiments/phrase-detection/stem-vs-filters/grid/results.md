# Grid placement: current detector vs cheap filters (21 Dec 2026)

Question: as the evidence for the 16-beat grid vote, which is better, the current phrase detector or the cheap filters?

**Setup.** Your 14 uploaded tracks. Bars come from the app's own pipeline (djg_fast: Beat This downbeats).
- **Current:** the phrase detector's evidence curve (novelty over chroma, MFCC and band levels, plus band-level jumps), with the vote from grid16c.py: take the 10 strongest peaks, and pick the bar phase (0 to 3 within 16 beats) with the most summed evidence.
- **Filters:** level jumps in the harmonic/percussive band filters (drums, bass, mid harmonic, side, kick band), each capped at 3 × 6 dB and summed. Same vote.
- **Combined:** both curves, each normalised, added together.
- **Yardstick:** Demucs stem in/out changes (6 dB or more, stem within 15 dB of the loudest stem), on the same bars. The best phase is the one holding the most stem changes. Blue Hawaii is a tie, so it is left out of the "picks the best phase" count.

| Evidence | Picks the stem-best phase | Stem changes on its 16-beat lines | Median vote margin | Tracks with margin under 10% |
| --- | --- | --- | --- | --- |
| Current detector | 12 of 13 | 63% | 41% | 1 |
| Current, phrase marks (DP result) | 12 of 13 | 63% | n/a | n/a |
| Combined | 11 of 13 | 61% | 35% | 3 |
| Filters | 9 of 13 | 56% | 17% | 4 |

The current detector and the filters agree on 9 of 14 tracks.

- The current detector's one miss is Lazywax: it picked phase 1 (29% of stem changes), while phase 2 held 35%. That's a near tie.
- The filters missed on Jam El Mar, Masarima and Skee Mask, and split the tie on Blue Hawaii the other way.

**Caveat.** The yardstick is made of level changes, which is the same kind of signal as the filters, so it if anything favours them. Austin Ato has only 1 stem change that qualifies.

Files: gridcmp.py (scoring), run2.py (frame-level stems and filters), raw/ (app analysis), frames/ (frame-level power).

# Follow-up experiments (22 Dec 2026), same 14 tracks, script exp.py

1. **Grid with anomalies** (`piecewise` + `piecewise2`). Each bar gets a grid phase. A strong change earns its evidence when it sits on a 16-beat line. Changing phase costs 1.5 × the track's typical strong-change evidence. Changes within 4 bars of the body edges are ignored, and a new phase needs at least 2 strong changes behind it.
   - Anomalies found: Masarima bar 25 (0:44); Mutsumi bars 57 (2:00) and 91 (3:11); Miss Kittin bar 113 (3:27); Jam El Mar bar 137 (4:23). The Jam El Mar one is ambiguous.
   - Stem changes on grid lines: 59.0% with one vote, 61.8% with anomalies. Stem changes after the anomaly follow the new grid on Masarima, Mutsumi and Miss Kittin.
2. **Beat-level check.** 16-beat novelty windows on the filter bands, voting over the beat inside the bar. Offset 0 won on only 6 of 14 tracks, and offset 3 often won. That matches changes that lead in a beat early (bass, fills, risers). It is not reliable evidence that the downbeats are wrong, so it was not used.
3. **Repetition vote** (structure features over 4-bar embedded chroma and timbre). It picked the stem-best phase on 7 of 13 tracks, against 12 for the current detector, and had low margins. Not useful in this form.
4. **Gating** (repetition and filters added only when the margin is under 15%). Same 12 of 13 as the current detector: no gain and no harm here.
