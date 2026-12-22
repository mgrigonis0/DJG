# Layered harmony: music-theory deep dive

Dec 18, 2026 · Martynas

_Copy exported 22 Dec 2026 from the [Claude Doc](https://claude.ai/artifact/JMcXZzgP2ewBtXPFP8mBK8), which is the live version._

## Short answer

Today’s green answers two questions: “is this the smoothest of the 12 possible key relations?” and “do the notes share a scale?”. It never asks “do the chords sounding at the same moment fit each other?”. Two tracks in the same key playing different chords at the same time (C under Dm, C under F) still come out green, because the score compares section averages and only ranks the real key against the other 11.

**Recommendation:** score bar over bar with the phrases aligned, and add a chord-fit check on each bar (roughness between the two tracks’ actual notes plus harmonicity, both fitted to listener ratings). A bar is green only if both today’s key score and the chord fit are green. On the 51 test tracks, 52% of today’s green bars stay green: 98% of bars where both tracks play the same chord, 36% where they play different chords, 27% of bars with a minor 2nd between the tracks.

Nothing in the app was changed.

## What today’s number measures

- **Relative, not absolute.** Roughness at the real key relation is compared with the average of all 12 transpositions. A score of 70 only needs the real key to be about 15% smoother than an average key. It never checks that the result is actually smooth.
- **Section averages.** Every bar of section A is in effect mixed with every bar of section B, so chord changes inside a section blur into one scale. Strict looks at 2-bar windows, but still against all offsets.
- **Scale fit** (one common major or minor scale) and **key fit** (Krumhansl–Kessler profiles).
- **Bass against bass is switched off**, and all three registers are placed at middle C, so low clashes are not treated as worse.

## Tests

### 1. Is the interval maths right? Yes

I checked the app’s roughness kernel against Bowling et al. (2018): listener ratings of all 298 two-, three- and four-note chords.

| Measure | Correlation with listener ratings (4-note chords) |
| --- | --- |
| App’s roughness kernel | .77 |
| Textbook Hutchinson–Knopoff roughness (real pitches) | .76 |
| Huron interval-class weights | .69 |
| Harmonicity (Harrison–Pearce) | .69 |
| App roughness + harmonicity | .80 |

The consonance core is as good as the published model. Harmonicity adds a little.

### 2. Does the pair score match what listeners hear when two parts are layered? Weakly

I split each listener-rated chord into two “tracks” and scored the pair, then compared with how listeners rated the whole chord.

| Pair score | 3-note chords | 4-note chords |
| --- | --- | --- |
| Today’s score | .59 | .48 |
| Chord fit (cross-track roughness + harmonicity change) | .63 | .53 |
| Lower of today’s and chord fit | .63 | .54 |
| Whole mix, including each part’s own notes | .79 | .81 |

Listeners judge the whole mix. The whole-mix measure is the best predictor here, but on your tracks it is too harsh (see “Not recommended”).

### 3. Same song, same key, different bars (your 51 tracks)

I layered bar t of a track over bar t+4 of the same track, so the key is identical and only the chords can differ.

|  | Today green | Chord fit green |
| --- | --- | --- |
| Both bars play the same chord | 91% | 89% |
| Bars play different chords | 64% | 20% |

This is the “notes fit a scale but it doesn’t sound harmonic” case: today’s score cannot see it.

### 4. Key-shift ground truth

Same setup, with the second bar transposed by 1 to 11 semitones. Today’s score is the best at catching a wrong key (k=0 beats a semitone shift 97% of the time; the chord fit alone 95%). The lower of the two keeps today’s 97%. So today’s relative score should stay; it is good at keys, just blind to chords.

### 5. What today’s green bars hide (aligned bar over bar, inside green sections)

| Inside today’s green bars | Share | Today’s mean | Chord-fit mean | Still green with chord check |
| --- | --- | --- | --- | --- |
| All | 100% | 86 | 70 | 52% |
| Minor 2nd between prominent notes of A and B | 16% | 83 | 65 | 27% |
| Tritone between prominent notes (no minor 2nd) | 3% | 83 | 65 | 32% |
| Mix has 6 or more prominent notes (scale cluster) | 2% | 83 | 63 | 14% |
| Same chord in both | 6% | 89 | 87 | 98% |
| Different chords | 65% | 84 | 66 | 36% |

Today’s score is only 3 points lower on bars with a minor 2nd between the tracks. Also, 39% of today’s green section pairs contain at least one red bar once the phrases are aligned.

## Theory topics, one by one

| Topic | What theory says | Today | Recommendation |
| --- | --- | --- | --- |
| Interval consonance and roughness | Unison, octave, 5th, 4th best; 3rds and 6ths next; m2, M7, tritone, M2, m7 worst | Covered by the roughness kernel; validated above | Keep |
| Minor 2nds, avoid notes, tritones by register | A note a semitone above a chord tone (♭9) is the harshest; tritone is milder; low register is roughest | The kernel ranks them correctly, but relative scoring and averaging dilute them | The chord-fit check on aligned bars catches them. A separate “worst clash” rule added nothing on listener data, so no extra rule |
| Chord to chord: shared tones | Layered chords that share tones form a richer chord: C over Am = Am7, C over Em = Cmaj7 | Invisible (section averages) | Chord fit; harmonicity rewards sets that form a recognisable chord |
| Functional relations and root motion | These describe chord successions (what comes next), not notes sounding together | Not in | No separate term. Chord labels from mixed audio are also unreliable |
| Bass against bass | Two different bass roots blur the chord; low clashes are the most audible (Eerola & Lahdelma) | Switched off | Depends on how you mix (question below). 8% of today’s green bars have bass notes a 2nd or tritone apart |
| Bass against the other track’s chords | The bass should be a chord tone of the harmony above it | Partly in | Included in the chord fit |

### How the earlier research doc compares

The doc recommended roughness plus harmonicity, register-aware placement and a low-percentile term for held clashes. The built scorer used roughness only, relative to transpositions, with registers flattened and bass-bass off. This deep dive confirms harmonicity helps a little. The biggest gap, which the doc did not name, is that the score is relative and averaged over time, so it never sees two different chords playing together.

## Chord table: C major (bass C) layered with another chord

| Other chord | Resulting sound | Today | Chord fit |
| --- | --- | --- | --- |
| C | same chord | 95 | 95 |
| Am | Am7 | 83 | 71 |
| Em | Cmaj7 | 82 | 62 |
| G | Cmaj9-ish | 65 | 55 |
| F | F against E (avoid note) | 74 | 57 |
| Fm | borrowed chord | 51 | 45 |
| Dm | 6-note cluster | 37 | 35 |
| Ab | ♭VI | 30 | 38 |
| D, B♭ | out of key | 27 | 26 |
| D♭, F♯ | semitone, tritone | 2–3 | 0–5 |

With the chord fit, green (70+) starts at the C over Am level. Where green should start is your call.

## Recommendation

1. **Score aligned bars**, bar t of A over bar t of B with phrase starts lined up (already in the pending fix list for the green-bars count), and build the section score from those bars.
2. **Add the chord-fit check per bar** and take the lower of today’s score and the chord fit. Roughness alone agrees with roughness plus harmonicity on 85% of bars and is much faster, so the Harmony filter could use roughness only if speed needs it.
3. **Keep today’s relative key score.** It is the best part for catching wrong keys.
4. **No separate rules** for avoid notes, tritones or root motion: the chord fit already covers them, and on listener data extra rules added nothing.
5. **Bass against bass:** on or off depending on your answer below.

### Not recommended

Judging the whole mix, including each track’s own notes, matches listeners best on isolated chords (.8), but on your tracks it marked even the same song over itself with the same chord only 53% green. It punishes busy tracks against everything.

## Questions for you

1. When you layer, do both basslines play, or do you swap the bass with EQ?
2. Where should green start in the chord table above?

## What changes for you

Fewer green matches, but more reliable ones: about half of today’s green bars would stay green (47% if bass against bass counts). The Harmony filter will return fewer tracks.

## Limits

No listening test on real DJ mixes exists; the listener data is isolated chords. The colour anchors are choices. The 51 test tracks are not your music. The best check is your ears on your own library after a build.

Scripts and data: /mnt/project-files/harmonic-theory/scripts/
