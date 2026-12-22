# Feedback notes (not built yet, waiting for Martynas's go)

> Copied 22 Dec 2026. The graph and compact-view items belong to the parked graph version of the app. The
> harmonic-mixing items were built between 18 and 20 Dec; current state is in `docs/STATUS.md`.

From 18 Dec, after the second alpha build:

1. Graph: link lines should run underneath the + bubbles. Now they overlap them.
2. Compact: too tall.
3. Compact: dragging the size slider resizes the window, which moves the slider under the cursor, so it can't be dragged. Martynas suggests + / - buttons here instead (or another way of using the slider).
4. Compact, text-fit rule broken: header ("DJ Graph" wraps, "Analysing 23/74 · 2 at a time" wraps, "Rescan" clipped), "Free play" cut to "Fre…" in the live strip, the energy value shows only "E …" in the track rows. Martynas: "look what happens to the top row, when it gets rescaled": the header wraps onto three lines when the compact size changes.

## Harmonic-mixing branch scope (Martynas, 18 Dec, waiting for go)
- Out: graphs, tags, notes, playlists.
- Stays: star rating for tracks, transition ratings.
- Filters only: key, BPM, energy, A->B transition score, track score.
- Set recording: a simple list of what was played, in order.
- As simple and neat as possible.
- Sets are kept; the only management is delete.
- Open: presets (probably out).

## Harmonic-mixing mockup follow-ups (18 Dec, not built)
- Reverse mode: click a section of Next; Now playing's sections turn red to green for how that section fits over each one.
- Section strip must sit directly under the waveform, same width, so sections line up with the waveform.
- Later, maybe: train or tune phrase detection on phrases Martynas marks. Not now.
- 18 Dec: reverse mode and aligned section strips are now in the harmonic-mockup (mockup only).
- 18 Dec: Harmonic match filter and "Hide same key" tick added to the harmonic-mockup.
- 18 Dec: window resizes vertically only; the width stays fixed (in the app: min width = max width). Shown in the mockup with a drag bar at the bottom.
