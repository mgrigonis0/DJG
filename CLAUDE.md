# SHP-Harmo (repo: djg)

Read [`docs/STATUS.md`](docs/STATUS.md) first: where the app stands, open pull requests, what is waiting on Martynas,
decisions already made, and what has been tried and rejected. Update it when any of that changes.

Rules that are easy to break:

- Develop from `harmonic-mixing`, not from `main` (no app there).
- Don't build the app or start a Mac build unless Martynas says so. Pushing changes under `app/` or `pipeline/` to a
  `claude/**` branch starts one; put `[skip ci]` in the commit message to avoid it (this skips the
  automatic tests too, so run them yourself).
- For anything visible, show a small mockup or picture before building it. Screen rules: `docs/spec/ui-rules.md`.
- Change `VERSIONS` in `app/backend/djg_backend/analysis/runner.py` when an algorithm's results change, or tracks
  already analysed keep the old results.
- This repo is public: no personal details, audio, or library listings.
