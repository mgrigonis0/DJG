# DJ Graph: optimisation log (18 Dec 2026)

This is a study only. Nothing in the app has been changed. All timings come from the cloud container
(Xeon, about 2.1–2.3 GHz, one core unless stated otherwise). The 2015 MacBook Pro is assumed to be 1.5–2× slower per core,
with 2 cores. Scripts are in `scripts/`, and the scorer work is in `../harmonic-speed/`.

## 1. Harmonic scorer (section scores, Harmony filter)
| version | ms per track pair (4 grids, Normal + Strict) | matches the app's scorer |
|---|---|---|
| app's score2.js (JS, in the UI) | 784–870 | reference |
| round 1: matrix form, shared windows, numba | 6.1 | 99.8% (off by 1 elsewhere) |
| round 2: pruning, quickselect | 2.5 | same |
| round 3: 2 products instead of 12, lazy windows | 0.68 | same |
| re-check: fixed the skip of note values below 1e-4 | 0.68 | **100%** (486,778 fresh + 119,808 old cells) |
| round 4: early stop in the scale search, no per-column sort | **0.54** (0.28 with 2 cores) | **100%** |

The full section matrices for the strips take 1.6 ms per pair. Per-track prep is about 20 ms, done once.
On the Mac: about 3 s for 74 tracks, about 10 min once for 1000 tracks, and about 1 s for each new track.

## 2. Track analysis (current pipeline: about 1.9–2.0 s of CPU per audio minute)
The pipeline was already 11× faster than the original scripts (pipeline/README.md). Profile per audio minute, 6 tracks:
tuning + bass + notes 0.64–0.68 s (34%), beats + chroma 0.41 s (21%), energy 0.25 s (12%), inverse STFTs 0.22 s (11%),
median filters + masks 0.18 s (9%), decode 0.10–0.13 s, STFT 0.06 s, waveform bands 0.01 s, app post-processing 0.04–0.05 s.
Inside those steps, librosa's three CQTs take about 32% of the time, pYIN 14% and the energy tempograms 9%.

| change | result | gain |
|---|---|---|
| CQT filter product without scipy's transposed copy (`fastcqt.py`, numba, same order of sums) | outputs bit-identical (6 tracks, every value) | sparse product 0.22 → 0.11 s per 4-min chroma; about 4% overall |
| percussive signal as `y - harmonic` instead of its own inverse STFT (`djg_lin.py`) | app outputs identical on 6 tracks (needs a wider check) | inverse STFTs 0.22 → 0.175 s/min, about 2% |
| tried: share the CQT's tuning estimate | changes results | not kept |

Conclusion: what's left without changing results is about 5–6%. Bigger gains would mean changing the analysis
(lower resolution, float32, fewer CQT bins), and none of that is recommended. On the Mac, 1000 tracks still take about
1.7–2.6 h once, in the background, and about 6–10 s for each new track.

## 3. Library scan
- 300 real MP3s (2.6 GB), first scan: 4.2 s. 82% of that is reading and SHA-1 hashing every byte, and 11% is
  about 2,100 separate SQLite writes. Rescan with nothing changed: 10 ms.
- Possible: one transaction per scan (saves about 0.5 s per 300). A fingerprint from size plus sampled chunks would be
  about 10× faster for first scans, but it changes how tracks are recognised, so it's not recommended without your go.
- (Side note: tinytag gets very slow on files that aren't real audio, about 0.3 s each. That doesn't affect real MP3s.)

## 4. Storage and state (1000 tracks, simulated from real analysis)
- Analysis DB: 67 MB. Library DB: 0.3 MB. Saving one track's analysis: about 15 ms.
- Track detail (opened on demand): 210 KB of JSON, of which per-beat notes are 115 KB. Loads in 13 ms.
  Storing notes as bytes instead of JSON would make it about 5× smaller. Optional.
- Full state: 2.06 MB of JSON, built in 100–160 ms plus 70 ms to encode. 84% of it is each track's waveform bands.
  **During analysis the UI reloads the full state after every finished track**, so 1000 tracks means about 2 GB of
  reloads. Sending only the changed tracks, or leaving the bands out of the state, would fix that.

## 5. UI (mockup with real analysis, 30 / 300 / 1000 tracks, Chromium)
- Start-up 0.2–0.3 s. Tab switches 10–40 ms, search 5–17 ms, picking a track about 30 ms. Heap 13–27 MB.
  The list shows 30 rows at a time, so the page size stays flat as the library grows.
- **The lag:** after picking and mixing, switching grid size or Normal/Strict blocks the screen for 2.2–4.7 s with
  30 tracks and 7.8–13 s with 100 tracks. That's the JS scorer running in the UI for the strips and the Harmony filter.
  With precomputed values (section 1) it becomes a lookup, like the other actions (under 20 ms).
- The UI only keeps 40 tracks' analysis in memory, so the Harmony filter can only score tracks whose detail has
  loaded. Precomputed values fix that as well.

## Recommended order (not built)
1. Scorer in the backend; Harmony values for every pair computed in the background and saved; strips on demand. (Fixes the lag.)
2. State reloads during analysis: only send the changed tracks.
3. Analysis: CQT product (exact) and the percussive shortcut, after a wider identical-output check. About 5%.
4. Scan: one transaction per scan.

## Built (18 Dec 2026, branch harmonic-mixing)
- Scorer in the backend (`app/backend/djg_backend/harmony/`): identical to score2.js on 606,586 section pairs plus a
  fixture with a 1-bar section and a section past the end (tests/test_harmony.py).
- Harmony values for every ordered pair are worked out after analysis by the background process (phase "Harmony" in
  the header), saved in analysis.db, and redone only for new or re-analysed tracks. 51 tracks: 2,550 pairs in under 15 s.
  Memory per worker: about 340 KB per track kept (1000 tracks: about 340 MB per worker while it runs).
- UI: Harmony filter = one request per playing track (20 ms); strips = one request per pair (3 ms, 0.9 s the very
  first time while the scorer loads). Grid and Normal/Strict switches: 0 ms of blocked screen (was 2–13 s).
- During analysis the UI asks only for the tracks that changed (/api/tracks?since=), not the whole state.
- Analysis: fastcqt + one inverse STFT fewer, identical on all 51 test tracks, about 4%.
- Scan: each file's changes saved together (database time 0.47 → 0.28 s per 300 files).
- Colours: the 9 oklch() colours (phrase markers, selection, stars, warnings, help) are now plain hex/rgba, which
  older macOS web views show.
