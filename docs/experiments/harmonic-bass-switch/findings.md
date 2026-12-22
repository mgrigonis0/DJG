# Why same-key tracks split red and green: Cap vs invercargirl (19 Dec 2026)

Both tracks come out as F# minor (11A) in the app's own pipeline, matching Traktor. Scored with the app's scorer
(`harmonic-meshing/score2.js`, Normal and Strict), 8- and 16-bar sections, Cap playing and invercargirl incoming.
Picture: `bass-variants.png` (16-bar sections, app colours: 40 red, 65 yellow, 90 green).

## What causes the split
1. **Cap's bassline sits on G, not only F#.** Across most of Cap the bass the app hears is G (about 2x F#) with F#.
   G is the flat 2nd of F#: Cap is F# minor in the phrygian flavour. It is not the kick: G carries only 17% of its
   energy in the first quarter of the beat (an even spread is 25%), so it is an off-beat bass note.
2. **invercargirl's lead/pads play G# and C#** (its high register is C#, G#, A). G# is natural/dorian F# minor.
3. **G against G# is a semitone (a flat 9th when the G# sits above the bass).** That single pair, Cap's bass G
   against invercargirl's high G#, is the largest share of the extra roughness in most red cells (25-46%).
4. A key label (F# minor) does not say which 2nd and 6th a track uses, so two "same key" tracks can still clash
   on one note. The scorer is right to flag it, provided the G really is in the bass.
5. Where Cap has little bass (the 118 s breakdown, bass 24% of its notes) everything is green. invercargirl's intro and
   outro (0-38 s, 340 s on) have almost no steady notes, so they get the neutral "safe" score whatever plays.
6. Some red is not the bass: Cap's intro (first 29 s) has G, F# and D in the mids with no C#, and stays red against
   most of invercargirl with or without bass.

Bass against bass already counts zero in the scorer (it assumes you never run two basslines at once). The bass
only counts against the other track's mids and highs.

## What a low-end switch changes (16-bar sections, Normal score, Cap playing)
| Variant | red | amber | green | mean |
|---|---|---|---|---|
| As now | 18% | 42% | 41% | 69 |
| Bass at half weight | 15% | 20% | 65% | 73 |
| No bass at all | 12% | 13% | 75% | 78 |

Strict score, same order: green 16% -> 29% -> 40%. 8-bar sections: green 44% -> 65% -> 69%.

Splitting by which bass is on (picture, bottom row):
- Cap's bass on, invercargirl's cut: still red, because Cap's G stays under invercargirl's G#.
- Cap's bass cut, invercargirl's bass on: nearly all green from 29 s onward.

So on this pair the red is one specific thing, Cap's G bass, and it goes away exactly when Cap's low end is out.

## Recommendation
- Don't add a plain global "ignore low end" switch. It hides real clashes (with Cap's bass up, the G against G#
  is audible) and turns some cells redder (normalising without bass makes the remaining mids weigh more).
- Better: model the bass swap. Score a transition as "incoming bass on, outgoing bass cut" (the usual low-EQ
  swap), or show both halves of the swap. On this pair that says plainly: mix it, but get Cap's bass out first.
- Optional and cheap: show in the clash tooltip which register drives the red ("Cap bass G vs G#"), since the
  scorer already lists the top note pairs.
- Separately worth a look: invercargirl's bass C# is 68% on the beat, so some of it may be kick pitch leaking
  in (the always-on kick removal in merge_stable.py is set to zero). C# is the 5th, so it does no harm here.
