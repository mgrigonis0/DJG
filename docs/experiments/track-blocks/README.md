# The track as 4-beat blocks

`blocks.py` reads the representation of a track (`track-representation 0.3`, track rebuild version 10) and its grid, and works out the
blocks of 4 beats from the first real "1". It needs only Python and writes no file: the representation stays the one place where facts
are stored, every timestamp as it was analysed. It is an information module. It has nothing to do with the app or with mixing yet.

    python blocks.py representation.json 7 8
    python test_blocks.py representation.json ...

What a block holds is described at the top of `blocks.py`.

## Decided by Martynas (25 Dec 2026)

- Every track is cut into 4-beat blocks from its first real "1", and each block holds what is in it.
- Where a place on the grid is needed, it is given in beats. The analysed timestamps are not converted (this replaced a first version
  that stored beats, commit 67a7efa).
- A note that rings over several blocks counts once, with a link in every later block it rings into. Its end is start + length.
- Musical intervals, triplets and dotted values included, must be available.
- Lean, but without losing raw information that may be useful later.
- An anomalous part must be understandable to later modules, for example right before a drop.

## Chosen while building, not yet confirmed

- **Anomalous part**: its blocks are counted backwards from the next steady "1" at that BPM, and marked as counted, not heard. The count
  on from the steady part before it is given beside it, with how well the drums keep each, and how far the two are apart (`slip`).
  Without a steady part after it, only the count from before is used. Without any, there are only seconds.
- **Before the first "1"**: counted back in the same way, blocks -1, -2 ... (there is no block 0).
- **Just before the "1"**: a sound less than 1/16 beat before it is listed in the new block, with its own timestamp.
- **Tempo change**: the block before it is cut short, and the new grid starts a new block.
- **Musical places** are eighths of a beat, or sixths where the same sound plays at least two different triplet places within about a
  beat and they fit clearly better. 1/3 and 3/8 are only about 20 ms apart, too close to tell from one hit.

## Checked

- Made-up tracks with known answers and 300 random ones with tempo changes and anomalous stretches: the representation is untouched, each
  note and hit is in one block, and links are in exactly the blocks a note sounds in.
- I Felt Love: 107 blocks, 39 links. Loos: 225 blocks, 215 links. The newest grid detector (`points2.py`) gives the grids they hold.
- 8 blocks of their grid called anomalous, at 44 places in the two: counting back gave the true blocks every time. `fit` was 0.28 to 0.97 there,
  and at most 0.20 with a count 3% too fast. `fit` cannot see a count that is half a beat off, `kick_fit` can (below 0 there).
  Neither can see a count that is off by whole beats: only `slip` tells of that, where there is a steady part on both sides.

These two are steady tracks, so the counts were bound to be right. Not tried: a real track with an anomalous part or a tempo change,
because `analyse.py` reads only the first grid point. Its notes in such a part would need checking too.
