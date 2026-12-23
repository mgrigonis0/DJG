# SHP-Harmo

> **Picking this project up? Start with [`docs/STATUS.md`](docs/STATUS.md)** (22 Dec 2026): the Mac app in [`app/`](app/),
> open pull requests, what is next and what was decided. The rest of this page describes the analysis code as of 16 Dec.

Audio analysis for DJ mixing: **key / harmonic compatibility** between tracks and a **1-10 energy rating** with an
energy curve per track. This repo holds the code, benchmarks, small results and research notes as they stood on
16 Dec 2026. Nothing was changed when moving it here: the scripts are byte-for-byte the project versions.

## What is where

| Folder | What it is |
|---|---|
| [`pipeline/`](pipeline/) | **The main way to run analysis.** `djg_fast.py` runs key detection and energy v3.1 together: decode once, one shared harmonic/percussive split, numba-accelerated median filter, pYIN and Viterbi, parallel workers. Outputs are identical to the original scripts (checked value by value on 9 tracks) at ~1.65 s CPU per audio minute (11x faster). See [`pipeline/README.md`](pipeline/README.md). |
| [`harmonic-meshing/`](harmonic-meshing/) | Key detection and harmonic-compatibility scoring. Original step-by-step scripts (`analyze.py` -> `beats.py` -> `beats_final.py` -> `beats_stable.py`), the scorer (`score.py`, JS ports `score.js` / `score2.js`), `merge_*.py` (phrase notes, scale, chord), and the **UI mockup** `index.html` with its `data.json`. Older iterations (`beats3.py`, `merge.py`, `merge3.py`, `merge_final.py`) are kept for history. |
| [`energy/`](energy/) | Energy rating. `energy.py` is **v3.1** (current). Earlier versions: `energy_v1.py`, `energy_v2_1.py`, `energy_v2_2.py`, `energy_v3.py`. Results JSON, `report.html` (+ `make_report.py`, `report_template.html`), and benchmarks: `benchmark_merp/` (listener ratings), `benchmark_house/` (Echo Nest / Mixed In Key on CC house tracks), `benchmark_v4_checks/`, `benchmark_v5_checks/` (v3.1 behaviour tests). `prototype_essentia_reference/` is a cross-check only, never shipped (Essentia is AGPL). Full history in [`energy/README.md`](energy/README.md). |
| [`benchmarks/runtime/`](benchmarks/runtime/) | Runtime measurements of the original scripts and the 1000-track estimate for a 2015 MacBook Pro. |
| [`docs/experiments/`](docs/experiments/) | One-off experiment scripts and notes (phrases, 16-beat grid, tempo, speed, harmony). Not part of the app. |
| [`docs/research/`](docs/research/) | Research write-ups: harmonic compatibility for DJ mixing (why roughness + harmonicity instead of Camelot), and energy rating research (club music evidence and datasets; copy of the [Claude Doc](https://claude.ai/artifact/6S2apXVJxti6Q7bnenpU5f), exported 16 Dec 2026, the Doc is the live version). |

## Running the pipeline

Python 3.13 was used. Install the dependencies:

```
pip install -r requirements.txt
```

### Key + energy for a set of tracks

```
python pipeline/djg_fast.py OUT_DIR WORKERS track1.mp3 track2.mp3 ...
```

Writes `OUT_DIR/raw.json`, `beats_stable.json`, `energy.json` and `timings.json`.
Set `WORKERS` to the number of physical cores, and at most (RAM in GB) / 2 (about 0.7-1.1 GB per worker for 3-6 min tracks).

### Pairwise harmonic scores and the mockup data

`score.py` and `merge_stable.py` are unchanged from the project and still use fixed paths: they read and write
`/tmp/work/` and load `score.py` from `/tmp/scripts/`. Until those paths are made configurable, run them like this:

```
mkdir -p /tmp/work /tmp/scripts
cp harmonic-meshing/*.py /tmp/scripts/
python pipeline/djg_fast.py /tmp/work 4 tracks/*.mp3
python /tmp/scripts/score.py 0 0 0 0 0.75 0.1 0.7     # -> /tmp/work/data.json
python /tmp/scripts/merge_stable.py                    # -> /tmp/work/data9.json (format of harmonic-meshing/data.json)
```

Both take under a second. The energy model alone can also be run on its own:
`python energy/energy.py energy/meta.json <audio_dir> energy_results.json`.

### The UI mockup

```
cd harmonic-meshing && python -m http.server 8000      # open http://localhost:8000
```

`index.html` loads `data.json`. Audio playback needs the tracks at `harmonic-meshing/audio/t0.mp3, t1.mp3, ...`
(numbered in the order of `data.json`); without them the analysis still shows but nothing plays.

## Test audio (not in git)

Audio is kept out of the repo (size and licences). It lives in the project's shared files:

- **FMA test set**: 51 Creative Commons tracks from the Free Music Archive, in `energy/test_tracks_fma/` of the
  project files, plus `energy/test_tracks_fma.zip` (412 MB). Artists, licences and source links are in
  [`energy/test_tracks_fma/CREDITS_and_LICENSES.csv`](energy/test_tracks_fma/CREDITS_and_LICENSES.csv), which is kept here.
  Put the MP3s back in that folder to re-run the benchmarks.
- **Crate tracks**: the 24 commercial tracks uploaded to the project (`uploads/hearth/`, named by upload id). Not
  redistributable. `energy/meta.json` maps the ids to artist, title and BPM.
- **MERP** benchmark audio (50 FMA tracks) was analysed locally only and is not stored; see `energy/benchmark_merp/README.md`.

## Paths inside the benchmark scripts

Many benchmark and research scripts were written for the project workspace and still contain absolute paths such as
`/mnt/project-files/...` (the project's shared files), `/mnt/project-files/uploads/hearth/...` (crate audio) and
`/tmp/...` caches (`/tmp/fma`, `/tmp/merp`, `/tmp/cache/feats.pkl`, `/tmp/v3`, `/tmp/v4`). They were left as they
are so the code matches the recorded results. To re-run one, either recreate those paths or edit them locally.
The main pipeline (`pipeline/djg_fast.py`, `energy_core.py`, `fast*.py`) has no fixed paths.

## Licences of dependencies

The shipped code uses librosa (ISC), numpy/scipy (BSD) and numba (BSD) only. Essentia appears solely in the
prototype cross-check folder and is not part of the product.
