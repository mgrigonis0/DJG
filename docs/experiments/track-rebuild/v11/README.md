# Version 11: the whole grid, and no copy of it

Version 10 with one change: `analyse.py` read only the first point of the grid. Now it uses the grid that holds at each moment (`Clock`):
after a change of tempo the new one, in an anomalous part the count back from the next steady "1", or on from the last steady part.

The tempo matters in one place only: notes are grouped into sounds partly by their length in beats and their place in the bar. Notes,
drum hits and their times never depended on it. Code that used the tempo without any effect on the result is gone (`Evidence`, `rep`).

The representation no longer holds the grid (format 0.4): the grid is a layer of its own, in its own file. Nothing in it needs the grid
to be read. To place it on beats or in blocks, see `../../track-blocks`.

    python analyse.py track.mp3 grid.json representation.json

`grid.json` is a list of points from the grid detector: `[{"time": 0.386, "bpm": 120.0, "sure": true}, ...]`, `bpm` null = anomalous.
The drum and note listeners are those of version 10, read from `models/`. How they were trained: version 10, `training/`.

Checked: I Felt Love gives the same notes, drum hits and sounds as version 10, to the last digit. Two tracks with an anomalous part ran
through: see the results in `track-blocks`.
