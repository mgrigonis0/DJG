Behaviour checks for v3 -> v3.1 (no human data). See the main README "v3.1" section for results.
invariance.py       alterations of 24 tracks (gain, MP3, padding, +hats, +kick, no drums, low-pass) -> invariance_results.json
kick_test2.py       realistic on-beat kick / hats on drumless music, and MP3 check with the fix -> kick_test2_results.json
ours_vs_mik_all.csv ours (v3) vs Mixed In Key on 64 tracks
hf_feature.py, hf_feature2.py  hi-hat activity ingredient (rejected)
timbre_fix.py, v5eval.py       timbre-above-150 Hz test (rejected), MP3 flatness floor (adopted), held-out splits
section_test.py, section_test2.py, curve_variants.py  breakdown/build-up/drop arrangements and curve variants
energy_v5_candidate.py         the candidate before the curve change (energy.py now = v3.1)
