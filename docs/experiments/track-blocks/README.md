# 4-beat blocks: references into a track's information

There are two layers of information: the grid (from the grid detector) and the rich representation (track rebuild version 11, or 10), each in
its own file. `blocks.py` holds no information of its own. A block, such as 10 or 10 to 13, only says which stretch of the
representation to read, and reading it gives what is there, with places in beats worked out from the grid. It needs only Python. It has
nothing to do with the app or with mixing yet.

    python blocks.py representation.json grid.json 10 13
    python test_blocks.py representation.json grid.json ...

What a block and a reading hold is described at the top of `blocks.py`.

## Decided by Martynas (25 Dec 2026)

- The grid and the analysis stay as they are, as two layers. A block is a reference for where to read in the analysis.
- Blocks are 4 beats long, from the track's first real "1".
- Where a place on the grid is needed, it is given in beats. The analysed timestamps are not converted (this replaced a first version
  that stored beats, commit 67a7efa).
- A note that rings over several blocks counts once, with a link in every later block it rings into. Its end is start + length.
- Musical intervals, triplets and dotted values included, must be available.
- Lean, but without losing raw information that may be useful later.
- An anomalous part must be understandable to later modules, for example right before a drop.

## Chosen while building, not yet confirmed

- **Anomalous part**: its blocks are counted backwards from the next steady "1" at that BPM, and marked as counted, not heard. The count
  on from the steady part before it is given beside it, with how well the drums and the notes keep each, and how far the two are apart (`slip`).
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

These two are steady tracks, so the counts were bound to be right. Real tracks with an anomalous part (Free Music Archive, analysed with
version 11):

- **simon_mathewson, "Dingdong"**: 120 BPM, anomalous 82.9 to 92.6 s, a breakdown before the beat comes back. The first kick back is on beat 1.00
  of its block. The notes in the breakdown keep the old count (`note_fit` 0.20, clearer in its first 6 s) and not the one back from
  the drop (-0.44); the beat comes back 0.39 beats off the old count (`slip`). Hardly any drums, so they cannot tell.
  So here `back` is right for the distance to the drop, and `on` for where the melody sits.
- **epsilon not, "space funk systems 199X"**: 108, then 124, anomalous 175.0 to 180.7 s, then 96 BPM. The kicks sit on the beats from
  the second block at 124 and from the first at 96. Only 5 notes and 15 hits in the anomalous part, too few to say more.
