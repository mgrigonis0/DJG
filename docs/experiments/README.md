# Experiments

Copied on 22 Dec 2026 from the project's shared folder (`/mnt/project-files/`), so they survive if the project does not.
Text only: scripts, patches and notes. Pictures, audio and intermediate data stayed in the shared folder.

None of this is part of the app. The scripts are unedited and were written for one-off runs, so most have fixed paths
(`/tmp/...`, `/home/user/...`, `/mnt/project-files/...`) and read files that an earlier script wrote. Expect to fix paths
before re-running one.

| Folder | What it holds | Read first |
|---|---|---|
| `module-one-grid/` | **23 Dec, the newest work:** the first marker and BPM (`pipeline/grid.py`), its tests, answers and licences | `README.md` |
| `phrase-detection/` | Phrase finder rework, 20 Dec (the final `seg*.py` became PR 14/16; drop and outro markers were not adopted) | `README.md` |
| `phrase-detection/grid16/` | Prototypes of the 16-beat grid in PR 19 | |
| `phrase-detection/beat-fix/` | Tempo ratio and drift fixes in PR 20 | `results.md` |
| `phrase-detection/stem-vs-filters/` | Separated stems and filters compared as evidence for phrase changes (both rejected) | `results.md` |
| `phrase-detection/stem-vs-filters/grid/` | Ways of placing the grid, anomalies | `results.md` |
| `phrase-detection/stem-vs-filters/grid/fma-test/` | **The newest work, not in any PR:** the grid on 51 more tracks, and the silence-plus-pickup rule (`gridx.py`, run by `runx.py`; `cuts.py`/`cutsall.py` find the silences) | `results.md` (stress test only), `docs/STATUS.md` for the rule |
| `harmonic-speed/` | Making pair scoring fast | `README.md` |
| `optimisation/` | App and analysis speed measurements | `README.md` |
| `harmonic-theory/` | Tests behind the bar-by-bar chord fit | `docs/research/Layered harmony music-theory deep dive.md` |
| `harmonic-bass-switch/` | Bass-swap scoring | `findings.md` |
