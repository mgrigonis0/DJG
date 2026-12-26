# Sections from the representation, first try (26 Dec 2026)

Asked for by Martynas: see how well the rich representation does at finding intros, drops, breakdowns and buildups. `sections.py` reads only the
representation (version 13) and the grid, never the audio. The rules are at the top of the file. Not part of the app.

    python sections.py representation.json grid.json [sections.json]

**How it was tried.** Rules written on I Felt Love, Loos, Back To Jazz and Petu, then run unchanged on the others. What that showed:

- I Go: the buildup, breakdown and both drops after them in the right places. Intro end one block early (fixed).
- Devotion: missed the buildup and the drop at 0:30, because the track opens without a kick (rule added).
- Right Here! Right Now!: missed the break at 2:31, where the kick plays on alone (rule added).
- Lowrider, run after those fixes: both breaks found, but the intro ended 20 s early and a break where nothing grows was called a buildup (both changed).

So the final rules have seen all eight tracks. The marks agree with a spectrogram of the audio. The added marks have not been checked by ear yet.

**Second round (26 Dec).** Martynas: not bad, but it missed some; the end of Lowrider and most of Devotion were empty. The information was in the representation, the rules
skipped it: they only looked at gaps of 4 blocks or more in the kick, and left endings out. Added: outros; thinner parts where bass, snare or hats go while the kick plays on; short
buildups (2 or 3 blocks) into a new part. The last two are always "less sure". This added 25 marks on 6 tracks and changed none of the earlier ones.

**Chosen here, not confirmed by Martynas:** 4 blocks without a kick make a breakdown; a drop is the moment kick and bass are back together; a buildup needs drums or
highs to grow, or the drums back with the bass still missing; the first full groove after an intro is a "less sure" drop.

**Not covered:** tracks with a tempo change or an anomalous part.

**Limits of the representation met here:** bass notes were taken for weak kicks in Loos 3:45 to 4:30, so weak kicks without other drums are not counted. Version 13 crashed on Lowrider
when a drum hit had no sound above 250 Hz; `track-rebuild/v13/drums.py` has a one-line fix.
