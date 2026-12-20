# Fast analysis pipeline (key + energy), Dec 16 (second pass the same day)

`djg_fast.py` runs the whole key pipeline (analyze.py -> beats.py -> beats_final.py -> beats_stable.py) and energy v3.1
for each track in one pass, several tracks at a time. **Outputs are identical to the original scripts**: on 9 FMA test
tracks every value matched exactly (raw.json 40,575 values, beats_stable.json 124,338, final data9.json 161,562, energy 10,332).

Run:
```
python djg_fast.py OUT_DIR WORKERS track1.mp3 track2.mp3 ...
cd OUT_DIR && python score.py 0 0 0 0 0.75 0.1 0.7 && python merge_stable.py   # unchanged, <1 s, paths pointed at OUT_DIR
```
Writes OUT_DIR/raw.json, beats_stable.json (same format as before), energy.json, timings.json.
Set WORKERS to the number of physical cores, and at most (RAM in GB) / 2.

## What changed (none of it changes results)
1. **Decode once** instead of 6 times (5 key scripts + energy).
2. **One STFT and one harmonic/percussive split** shared by every step. The split was computed 6 times; the margin-1 and margin-2
   versions and energy's power-spectrogram version all come from the same two median filters.
3. **Dead work removed.** beats.py's note bands (its R, a 252-bin CQT and a 2nd STFT) and beats_final.py's mid/high bands were
   computed and then overwritten downstream; only the parts later scripts read are kept.
4. **Exact median filter in numba** (`fastmed.py`): same output as scipy's, 8x faster (6.3 s -> 0.74 s on a 3-min track).
5. **pYIN bass tracker 2x faster** (`fastpyin.py`): librosa's per-frame Python loop moved to numba, same arithmetic; f0 and voicing
   bit-identical on test tracks (`pyintest.py`).
6. **Parallel workers**, one per core.

`energy_core.py` = energy.py v3.1 plus an `analyse_shared()` entry point that accepts the shared spectrogram; its CLI and `analyse()` are unchanged.

## Second pass (all still bit-identical on the 9 test tracks)
7. **Viterbi decoding in the pitch tracker 6-8x faster** (`fastviterbi.py`): the allowed pitch moves lie on ~190 diagonals of the
   666x666 transition matrix, so each step runs diagonal by diagonal as a vectorised max/select over contiguous memory.
   Same additions, same tie-breaking. It also keeps 2 rows of scores instead of all of them, and 16-bit back-pointers.
8. **Median filter 2x faster again** (`fastmed2.py`): 32 columns at once, each keeping its window sorted with branch-free
   delete/insert (`w'[i] = w[i] < old ? w[i] : w[i+1]`, then `w''[i] = max(w'[i-1], min(w'[i], new))`), which vectorises.
9. **All three soft masks in one pass** (`fastmed.hpss_masks`): 10x faster than three librosa.util.softmask calls, same float32 maths.
10. **Decoding 1.5x faster** (`load_mono`): librosa averaged the two channels through a slow strided path; (L+R)/2 in float32 is the same number.
11. **np.add.at replaced** by plain row sums in the same order (it was 5% of the time).
12. **Lower memory**: the complex spectrogram and masks are freed right after the three inverse STFTs, and the Viterbi changes
    above. Peak per worker: 3-min track 1.0 -> 0.73 GB, 10-min track 2.4 -> 1.6 GB.

Tried and not kept: caching CQT filter banks across tracks (no measurable gain; also showed why the output check matters, since
librosa rescales those filters in place). Not tried because they change results: lower sample rate, float32 everywhere,
a different MP3 decoder, sharing one tempogram between the energy tempo steps (they use different window lengths).
The STFT and CQTs can't share FFTs: the CQT runs its own frame sizes per octave.

## Speed (cloud container, Xeon 2.3 GHz)
| | seconds of CPU per audio minute |
|---|---|
| Original scripts (measured end to end) | 18.4 |
| First pass | 2.3 |
| Second pass | 1.65 (11x faster than the original) |

Remaining cost per audio minute: pitch tracker + note CQTs 0.57, beat tracking + chroma 0.47, energy 0.20, inverse STFTs 0.17,
median filters + masks 0.14, decode 0.11.
Parallel (18 tracks, 57 audio-min): 1 worker 95 s, 4 workers 32 s (3x), total memory 3.4 GB.

## 1000 tracks on a 2015 MacBook Pro (6-min average; x2/3 for 4-min tracks)
Assumes its cores are 1.3-2x slower than the container's.
| | original scripts | now |
|---|---|---|
| 13" (2 cores) | 43-66 h (one at a time) | 1.7-2.6 h |
| 15" (4 cores) | 43-66 h (one at a time) | 1-1.8 h |
Memory: ~0.7-1.1 GB per worker for 3-6 min tracks, so 4 workers fit in 8 GB.

## Third pass (18 Dec 2026), outputs identical on all 51 test tracks (raw, beats_stable, energy, waveform, app records)
13. **CQT filter product without a transposed copy** (`fastcqt.py`): librosa multiplies a sparse filter basis by each
    octave's STFT; scipy first copied the STFT into C order. A numba loop reads it as it is, same sums in the same order.
14. **One inverse STFT fewer**: the inverse STFT is linear and the margin-1 masks add up to 1, so the percussive signal is
    the signal minus its harmonic part.
Together about 4%: 1.88 -> 1.81 s of CPU per audio minute (51 tracks, 193 audio-min, 4 workers).

## Downbeats (19 Dec 2026): Beat This! small0 in numpy

`beatthis.py` finds bar 1 with the Beat This! downbeat network (CPJKU, MIT), run with numpy only (no ONNX/PyTorch
runtime ships for Intel Macs on macOS 12). `models/beatthis_small0.json/.npz` is the official small0 ONNX export with
every input-independent value folded for a fixed 10 s window; outputs match onnxruntime within 1e-4
(`app/backend/tests/test_beatthis.py`). It listens to one 10 s slice per minute and bisects only where two slices
disagree about bar 1, then a Viterbi over beats lets bar 1 change phase after a stray half bar. Cost about 0.75 s per
audio minute (~40% of analysis). Test: 8 tracks + 16 copies with 1 extra bar / 2 extra beats: bar lines right on both
sides in 8/8 and 6/8 (others 62-68%); the old kick-phase guess was a beat off from Beat This in 5 of the 8 originals.

## Fourth pass (19 Dec 2026): speed-up to the limit, outputs identical on all 51 test tracks
Every stage was profiled and rewritten where it helped; every change gives bit-identical output
(full raw records, beats, energy, waveform and app records compared on all 51 FMA tracks).
- Downbeat network (beatthis.py): fused element-wise chains (GELU, norm, rotary, bias+residual) as
  numba kernels, in-place buffer reuse with correct reference counts, in-place softmax with a
  vectorised exp, convolution as one matrix product. 0.70 s to 0.21 s per slice (logits within
  2e-5 of onnxruntime, as before).
- pYIN: difference function on contiguous rows (2.5x), piptrack in numba.
- CQT: filter bank cached per settings (0.29 to 0.19 s per CQT).
- Tempogram autocorrelation along the contiguous axis (fastac.py, ~30% faster).
- istft with in-place normalisation and a cached window (fastistft.py, 2x).
- HPSS masks with error_model='numpy' (3x); median filters at 64 lanes (2x on AVX2 and AVX-512).
- One mel spectrogram shared by onset envelope and mel features.
- Harmony pair filter (barscore.py): vectorised bar-pair sums, per-track section maps, fused
  score + run scan: 1.5 to 0.68 ms per pair, identical on 110 pairs.
- Workers: one BLAS/OpenMP/vecLib/numba thread each, nice 5, Hyper-Threads used when RAM allows
  3 GB per worker (never more than RAM_GB/2 workers).

Speed, single core, seconds per audio-minute: 2.04 to 1.37 (-33%).
51 tracks with 4 workers: 3.26 to 2.19 s per audio-minute. Peak memory for a 3.6-min track 1.6 to 0.9 GB.

What is left is not worth more without changing results: BLAS matrix products in the network
(near peak), FFTs inside librosa, the pYIN Viterbi (already diagonal-banded and vectorised).
Measured but not applied, because it changes results slightly: float32 FFT windows, ~4.5% faster;
on 51 tracks key, BPM, energy, bars and phrase boundaries were unchanged, 22 of 23,716 beat note
values moved (max 5 of 100), phrase chroma changed in the 3rd decimal.
Fix (19 Dec 2026, phrase marks a beat or two off): the bars were laid on librosa's beat grid, whose tempo is often a
little off (it settles on round BPMs: 126.19 for a 126.0 track), so bars slid most of a beat against the music over a
track; its beats also sat 20-100 ms off the network's (on the off-beat in one track), so the downbeat window missed
the peaks and slices came out "unsure". `grid_fit` now sets tempo and phase from the network's own beats in the heard
slices (search within +-0.6% of librosa's tempo); a slice is also "sure" on a clear relative lead; the Viterbi
evidence is scaled so a heard downbeat counts 1. No extra slices. Check on 13 FMA tracks, originals and copies with 1
or 2 beats inserted, scored as the share of the network's whole-track downbeat peaks that a bar line hits within 70 ms:
originals 55% -> 73%, +1 beat 53% -> 70%, +2 beats 50% -> 71%; no track worse. Not fixed: two tracks where the
network hears a different beat level than librosa (swung hip-hop, 84 vs 126 BPM) keep librosa's grid.

## Fifth pass (20 Dec 2026): for the 2-core 2015 MacBook Pro, outputs identical on all 51 test tracks
Measured on the Mac (from its own analysis timestamps): one track every ~20 s with 2 workers, ~40 s per track per
worker, about 4x slower per core than the cloud container. Not heat, swap, Rosetta or extra threads (checked there).
- Network attention one head at a time (`beatthis._run_fused('attn')`): the same per-head matrix products numpy's
  stacked matmul makes and the same row softmax, so values are identical, but the 500x500 scores of one head (1 MB)
  stay in cache instead of all heads' scores (up to 32 MB) going to memory and back. Network 8-12% faster per slice
  here, more where the cache is small; lower peak memory.
- Each analysed track now writes one line to the background process's log (time, s per audio minute, CPU share, peak
  memory, time per step), and `DJG_WORKERS` overrides the worker count, so a slow Mac can be diagnosed and other
  worker counts tried without a new build.

Tried and not kept:
- STFT computed frame-major (FFTs along contiguous memory, big blocks): identical values, no faster.
- Fewer downbeat slices. Quality check: 51 tracks + copies with 1 or 2 beats inserted (153 cases), share of the
  network's whole-track downbeat peaks hit by a bar line within 70 ms. Now 2.96 slices per audio minute, 71.5 / 71.2 /
  69.9%. Not bisecting both halves after an unsure slice: 2.76 slices/min, same quality, 146 of 153 identical (about 3%
  of analysis time; changes results, so left out). Also skipping the gap fill: 2.07 slices/min but 15 cases lose up to
  13 points. Coarser bisection (20 s): worse on 4-34 cases.
- Under memory-bandwidth pressure (3 copy loops beside it) every step slowed alike (+15%): no step stands out as
  cache-bound on this machine.
