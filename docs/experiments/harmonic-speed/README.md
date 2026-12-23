# Faster section scoring: study (18 Dec 2026)

`fast.py` is a bulk port of harmonic-meshing/score2.js (Normal `s` and Strict `st`), scoring every section pair of two
tracks at all four grid sizes at once. Same maths, rearranged:

- Roughness `a·K·b` is bilinear, so all 2-bar windows of A against all windows of B, for all 12 transpositions, is two
  matrix multiplications instead of ~15,000 multiply-adds per window pair in a loop.
- The 2-bar windows are the same for 4, 8, 16 and 32-bar grids, so one window matrix per track pair serves all four.
- Everything that depends on one track only (window products, section means, scale and key fits) is computed once per track.
- The Strict 10th-percentile step runs as one compiled loop (numba, already used by the analysis).
- The per-beat clash list and note-pair list in score2.js are not needed for the scores and are skipped.

## Results (cloud Xeon 2.1 GHz, one core)
- score2.js: 870 ms per track pair (all section pairs, 4 grids).
- fast.py: 6.1 ms per track pair, plus 16 ms once per track. About 140x faster.
- Agreement on 119,808 section-pair scores (10 tracks, all ordered pairs, all grids): Normal identical for 99.84%,
  Strict identical for 99.88%, the rest differ by 1 point (rounding of floating-point sums).

Run: `node ref.js` (reference scores from the JS scorer), then `python3 cmp.py` and `python3 bench2.py`.

## Rounds 2 and 3 (`fast2.py`, `fast5.py`)
- Round 2: pruning for the Harmony filter (Strict is never above Normal, so a section pair whose Normal can't beat the
  best Strict found so far is skipped), shared window list per grid, quickselect instead of sorting. 2.5 ms per pair.
- Round 3: `rel c` only needs the mean over the 12 transpositions and transposition 0, and
  sum_k a·K_k·b = a·(sum_k K_k)·b, so 2 products instead of 12. The whole per-grid step is one compiled function, and the
  2-bar window roughness is computed lazily, only for the window pairs the Strict search visits (12% of them).
- Harmony-filter values (`pair_harmony`, 4 grids x Normal/Strict): 0.68 ms per pair on one core, 0.42 ms with 2 workers.
  Full section matrices for the strips (`pair_scores`): 1.5 ms per pair. Per-track prep: 20 ms once.
- Results are identical to round 2; vs score2.js still 99.84% / 99.88% identical, max 1 point.

Run: `python3 cmp5.py` (accuracy + speed), `python3 par5.py` (2 workers).

## Re-check and round 4 (`fast2t.py` + `fast8.py`)
- Fresh test: 20 tracks never used before (`ref_fresh.js`), 380 ordered pairs, 486,778 section scores from score2.js.
- The earlier "off by 1" cells were NOT float rounding: score2.js `rough()` skips note values below 1e-4, the port didn't.
  `fast2t.py` zeroes those values before the products (mathematically the same). Now Normal and Strict are 100% identical
  on all 486,778 fresh cells and all 119,808 old cells, every grid; Harmony averages identical (max diff 0.000).
- Round 4: scale search stops early once no remaining scale can win (same tie rule), no per-column sort in Strict (only
  ~1.7 sections per column are ever checked), window data stored row-major.
- Timings (cloud Xeon, fresh runs): score2.js 784 ms per pair. pair_harmony 0.53-0.55 ms one core, 0.28 ms with 2 workers.
  pair_scores (full matrices for strips) 1.6 ms. Per-track prep ~20 ms once.

Run: `node ref_fresh.js` then `python3 verify.py` (accuracy), `python3 bench8.py`, `python3 par5.py` (speed).
