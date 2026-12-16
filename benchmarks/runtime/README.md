# Runtime of key + energy analysis (measured 2026-12-16)

Machine: cloud container, 4 vCPU Intel Xeon (Sapphire Rapids, 2.3 GHz base), librosa 1.1.0, numpy 2.5, scipy 1.18, one thread per process.
Sample: 13 of the 51 FMA test tracks (every 4th file, 1-10 min, mean 3.9 min).

## Seconds of compute per minute of audio, one core (container)

| | s per audio-min | peak memory per process |
|---|---|---|
| MP3 decode + resample to 22.05 kHz | 0.23-0.34 | |
| Energy v3.1 (energy.py), incl. decode | 2.95 | median 0.6 GB, 1.3 GB on a 10-min track |
| Key pipeline, decode once, HPSS twice (bench.py) | 8.4 | median 1.0 GB, 2.3 GB on a 10-min track |
| Key pipeline as the scripts run today (5 decodes, 5 HPSS passes) | ~16.7 (8.4 + 3 extra HPSS at 2.46 + 4 extra decodes at 0.23) | same |
| **Both, as written** | **~19.7** | |
| **Both, one decode and one shared HPSS** | **~6.5** (estimate from stage timings) | ~1-2 GB |

Biggest costs: the HPSS median filter (2.2 s per audio-min each pass; 6 passes as written), pYIN bass tracking (1.1), beat tracking (1.2).
Parallel: 4 processes on 4 vCPUs ran at the same per-track speed as 1 (energy 9.0 vs 8.8 s, key 26.5 vs 25.8 s), so scaling is close to linear across real cores.
HPSS at 11.025 kHz: median filters 1.10 vs 2.23 s per audio-min (halves it; would change results slightly, untested for accuracy).

## 1000 tracks on a 2015 MacBook Pro

Assumptions: Haswell/Broadwell mobile i5/i7 is 1.3-2x slower per core than this container (older cores, no AVX-512, throttling under long full load).
13" = 2 cores/4 threads (~2.3 cores of useful throughput); 15" = 4 cores/8 threads (~4.5). Average DJ track 6 min (6000 audio-min); for 4-min tracks multiply by 2/3.

| Setup | 13" (2-core) | 15" (4-core) |
|---|---|---|
| Scripts as written, one at a time | 43-66 h | 43-66 h |
| As written, parallel across cores | 19-29 h | 10-15 h |
| One decode + shared HPSS, parallel | 6-10 h | 3-5 h |

## Update (same day): optimised pipeline
See `pipeline/README.md`. One decode, one shared split, exact faster median filter and pitch tracker, parallel workers:
2.3 s per audio minute on one core (was 18.4), identical outputs. 1000 tracks on the 2015 MacBook Pro: about 2.5-4 h (13") or 1.5-2.5 h (15").
