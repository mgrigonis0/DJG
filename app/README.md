# SHP-Harmo alpha app (macOS)

The first runnable SHP-Harmo: the agreed alpha mockup (`alpha-mockup/index.html` in the project files, 17 Dec 2026)
turned into a desktop app on your real music, with the analysis pipeline from [`pipeline/`](../pipeline/) running in the
background. Design and data decisions are in [`docs/spec/app-design.md`](../docs/spec/app-design.md) and
[`docs/spec/data-model.md`](../docs/spec/data-model.md).

## Installing the alpha

1. Get the `.dmg`, either:
   - from the latest run of the **SHP-Harmo app** workflow (repo > Actions > SHP-Harmo app > the run > Artifacts >
     `SHP-Harmo-alpha-macOS`; a zip with the `.dmg` inside; Apple Silicon only), once GitHub Actions can run on the
     account, or
   - by building it on your Mac: `bash app/build-mac.sh` from the repo folder (needs Python 3.13, Node and Rust; the
     script says how to install them with Homebrew). The finished `.dmg` opens in Finder.
2. Open the `.dmg` and drag **SHP-Harmo** to Applications.
3. The app isn't signed with an Apple developer certificate, so macOS blocks the first start:
   - macOS 14 and earlier: right-click (or Control-click) SHP-Harmo in Applications > **Open** > **Open**.
   - macOS 15 and later: open it once, then System Settings > Privacy & Security > scroll down > **Open Anyway**.
   - If macOS says the app "is damaged", run this once in Terminal: `xattr -dr com.apple.quarantine "/Applications/SHP-Harmo.app"`
4. In the app, press **+** next to **Folders** and choose your music folder. It is scanned, then analysed in the
   background (about 1 to 2.6 hours per 1,000 tracks on a 2015 MacBook Pro); the header shows progress. Tracks appear
   at once and get their key, BPM and energy as they finish.

Your data lives in `~/Library/Application Support/SHP-Harmo/`: `library.db` (your ratings, tags, notes, crates,
presets, graphs; back this one up) and `analysis.db` (rebuildable from the audio).

The app was called DJ Graph until 19 Dec 2026. On its first start, SHP-Harmo moves `~/Library/Application Support/DJ Graph/`
to the new folder, so your library carries over. The old **DJ Graph** app in Applications can then be deleted.

## How it is built

```
 ┌─────────────── Tauri shell (src-tauri/, Rust) ───────────────┐
 │ window with the UI (ui/)          starts and stops ──────────┼──▶ background process (backend/, Python)
 └──────────────────────────────────────────────────────────────┘     local API on 127.0.0.1 + token
        UI ──── fetch /api/... , /audio/... ───────────────────────▶  ├─ storage/   interface + SQLite (2 files)
                                                                       ├─ analysis/  scan, cache, pipeline runner
                                                                       └─ server.py  the API
```

Four separate parts:

| Part | Where | Notes |
|---|---|---|
| UI | `ui/js/app.js`, `ui/styles.css` | The mockup's code, with "real:" comments where it now uses real data. |
| Scoring | `ui/js/scoring.js`, `ui/js/graph.js`, `ui/vendor/score*.js` | Suggestion scoring and graph rules from the mockup; per-section harmonic matching is `harmonic-meshing/score.js` + `score2.js` unchanged. Unit tests in `ui/test/`. |
| Storage | `backend/djg_backend/storage/` | The data interface of data model 8.1 (`interface.py`) with SQLite behind it. Any other store must pass `backend/tests/test_store_contract.py`. |
| Analysis | `backend/djg_backend/analysis/` | Scans your folders, recognises tracks by their audio (moved, renamed and duplicate files), marks missing files, and analyses only tracks with no result for the current algorithm versions (`runner.VERSIONS`). Runs `pipeline/djg_fast.py`, then `postprocess.py`, which is `score.py` + `merge_stable.py` per track with identical output (`tests/test_postprocess_matches_scripts.py`). |

## Developing

```
pip install -r requirements.txt tinytag pytest pyinstaller
python app/backend/djg_main.py --ui app/ui --port 8765 --token dev     # then open http://127.0.0.1:8765/?t=dev
cd app/backend && python -m pytest -q tests                            # storage, scan, analysis
cd app && npm install && npm test                                      # scoring and graph rules
cd app && npx tauri dev                                                # the desktop window (needs Rust); uses python3 from PATH
```

Building the `.dmg` locally on a Mac (what the workflow does):

```
pyinstaller --noconfirm --distpath app/backend/dist --workpath build/pyi app/backend/djg-backend.spec
cd app && npm ci && npx tauri build --bundles app,dmg
```

## Not in this alpha

Parked as agreed: live sync with DJ software, and the other items in the troubleshooting doc. Audio formats are the
ones the bundled decoder reads (MP3, WAV, AIFF, FLAC, OGG); M4A/AAC is not supported yet.
