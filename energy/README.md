# Energy level (1–10) — SHP-Harmo

- `energy.py` — **the product algorithm**. librosa (ISC) + numpy/scipy (BSD) only. Gives a 1–10 track number, quietest/peak values, and an energy curve every 0.5 s.
  Run: `python energy.py meta.json <audio_dir> energy_results.json`
- `make_report.py` + `report_template.html` → `report.html` (scores + curves for the test tracks).
- `prototype_essentia_reference/` — **prototype only, never shipped.** Essentia (AGPL) classic algorithms run locally as a cross-check. No Essentia models (CC BY-NC-ND) are downloaded or used, and no Essentia code is copied into `energy.py`.

Tuning knobs live at the top of `energy.py`: `ANCHORS` (what counts as low/high for each ingredient) and `WEIGHTS`.
Scale is fixed (not relative to the library), so scores stay stable as the library grows. Sanity check: drum-less pad ≈ 1.4, hard 142 BPM synthetic loop ≈ 7.0.

## Version 2 (current)
`energy.py` is now v2: adds beat clarity, spectral flux (change rate), spectral flatness (noisiness) and 40–120 Hz movement, based on published research (see the "What makes a track feel energetic" doc). The old version is kept as `energy_v1.py` / `energy_results_v1.json`.

## Version 2.2 (current)
- Track number: unchanged v2.1 formula (best match with listeners: 0.87 on MERP; 0.68 vs Echo Nest on 51 CC house tracks).
- Section curve: kick presence added (15%), and bright/noisy/busy sounds count half when no kick plays (tension, not energy). Smoothing 4 s.
- Report labels intro / breakdown / build-up / outro from where the kick drops out.
- Old versions kept: energy_v1.py, energy_v2_1.py. Benchmarks: benchmark_merp/, benchmark_house/.

## Version 3 (current)
- No tempo bonus (it marked slow, heavy tracks down).
- "Beat clarity" now measures groove repetition at any metrical level (0.25-2.2 s lags, 8 s windows), so broken/swung/half-time grooves aren't penalised.
- Tempo detection votes between kick-band and full-band estimates (59/64 within 4% of Mixed In Key).
- Validation (benchmark_house/holdout.py): listeners 0.88 (was 0.86), Echo Nest 0.64 (0.68), Mixed In Key 0.51 (0.33), MIK+Echo Nest consensus 0.91 (0.78). Chosen in 115 of 200 held-out splits; gains on consensus and MIK are outside bootstrap noise, the Echo Nest drop is not.
- Tried and rejected: "hit force" and "event density" (both made held-out results worse).
- Previous version kept as energy_v2_2.py.

## Version 4 investigation (Dec 13): no model change
- "Bright, busy tracks overrated": not supported. Over-rating in house tracks follows rhythm regularity, not brightness; re-weighting toward or away from it made other references worse. Of the two examples, Echo Nest agrees Nothing Like Captain Crunch is high-energy (0.85).
- Scale calibration to Mixed In Key's spread: stretching our scale (x1.6) did not reduce held-out error (0.71 -> 0.73 points; within 1 point 90% -> 85%). Unstretched scale already lands within 1 point of Mixed In Key on 90% of 64 tracks.
- Crate (13 tracks) vs Mixed In Key: 0.58, 95% CI 0.15-0.85; a random ranking can reach 0.56. The 0.68 -> 0.52 change was within noise. Main disagreements (The Beach, Where The Party At) are tracks where Mixed In Key and Spotify contradict each other.
- Scripts: benchmark_v4_checks/.

## v3.1 — behaviour checks without human data (Dec 16)
Scripts and raw results: `benchmark_v5_checks/`.

**Pass/fail tests** (24 real tracks: the 13 crate tracks + 11 FMA house tracks), change in the track number:
| alteration | expected | v3 | v3.1 |
|---|---|---|---|
| add hi-hats (-20 dB) | up | +0.46 (23/24 up, 1 flat) | same |
| drums removed (HPSS) | down | -1.78 | same |
| 800 Hz low-pass | down | -2.30 | same |
| 20 s silence at both ends | ~0 | -0.06 | same |
| re-encode 128 kbps MP3 | ~0 | **-0.29 (fail)** | **-0.08** |
| gain -6 dB | ~0 | -0.21 | same (kept on purpose, see below) |
| on-beat kick added to drumless music | up | +0.32 (24/24 up) | same |
| kick added to hats-only music | up | +0.07 (only 62% up) | same (known weakness) |

- MP3 fix: flatness now floors each frame at -60 dB below its peak, so encoder gaps don't read as "less noisy". No cost on outside ratings (held-out 0.790 vs 0.792, wins 44% of splits).
- Loudness: removing it fixes the gain test but loses agreement on 99% of held-out splits, so it stays (0.2 points per 6 dB).
- Measuring brightness/noise/fullness only above 150 Hz (so a kick can't make a track "duller") badly hurt agreement (Echo Nest 0.63 -> 0.40). Rejected. The whole-spectrum balance carries real information.

**Ours vs Mixed In Key, 64 tracks:** no track differs by 3+ points; one by 2+ (King of The Kitchen, 6.3 vs 9). Mean gap 0.73, 75% within 1 point. Our range is narrower (4.7-7.9 vs 3-9). By rank, 9 tracks disagree strongly; Echo Nest sides with us on 6 of them and with MIK on King of The Kitchen and Neptun. List: `benchmark_v5_checks/ours_vs_mik_all.csv`.

**Hi-hat/cymbal activity ingredient:** two designs (per-bin dB flux; band-summed hit rate). Both help across genres (listeners 0.72) but are flat or negative within house (Echo Nest -0.10 to -0.52) and lower every reference when added. Rejected: nearly every house track has steady hats, so hat activity doesn't separate energy levels there; brightness/noisiness/hits already cover it.

**Section test:** 96 s arrangements built from each track's strongest-kick 32 s: breakdown (drums removed) -> build-up (drums removed + accelerating snare roll + noise riser) -> drop (original). 13 of 24 constructions were valid (drum removal really removed the kick). Breakdown < build-up in 13/13. Drop > build-up only 10/13 in v3: a snare roll is perfectly regular, so beat clarity read it as maximum groove.
v3.1 fix: beat clarity joins the "tension" ingredients that need a kick under them, and the gate goes 0.5 -> 0.75. Result: drop > build-up 12/13, and on 69 real breakdowns the curve rises at the drop 81% -> 87%, dips 1+ point 46% -> 51%. The track number is unaffected (moves at most 0.1, from the MP3 fix).
