# The track as 4-beat blocks

`blocks.py` takes the representation of a track (`track-representation 0.3`, track rebuild version 10) and its grid, and cuts it into
blocks of 4 beats from the first real "1". It needs only Python. It has nothing to do with the app yet.

    python blocks.py representation.json blocks.json [grid.json]
    python blocks.py --show blocks.json 7 8
    python blocks.py --back blocks.json representation.json
    python test_blocks.py representation.json ...

## Decided by Martynas (25 Dec 2026)

- Every track is cut into 4-beat blocks from its first real "1", and each block holds what is in it.
- Places and lengths are in beats. Only the grid holds seconds.
- A note that rings over several blocks is stored once, with a link in every later block it rings into.
- The length is stored; the end is start + length.
- Musical intervals, triplets and dotted values included, must be writable.

## Chosen while building, not yet confirmed

- **Exact and musical**: each place is stored twice, `beat` 2.764 and `near` "2 3/4", so the playing is not lost.
- **Musical places** are eighths of a beat, or sixths where the same sound plays at least two different triplet places within about a
  beat and they fit clearly better. 1/3 and 3/8 are only about 20 ms apart, too close to tell from one hit.
- **Just before the "1"**: a sound belongs to the block of its `near` place, so a kick 5 ms early opens the new block.
- **Before the first "1"**: block 0, counted back in the first tempo. Left out if nothing starts there.
- **Anomalous stretch**: one block of its own, as long as the stretch, marked unsure. Its beats go on in the tempo before it.
- **Tempo change**: the block before it is cut short, and the new grid starts a new block. The beat count of the track goes on.
- **Sounds** (what each drum and synth is like) are stored once per track. Each block names those it uses.
- Properties of a sound itself, such as the attack, stay in milliseconds.

## Checked

- Made-up tracks with known answers, and 300 random ones with tempo changes and anomalous stretches: nothing is lost or doubled, the links
  are right, and beats turn back into the same seconds.
- I Felt Love: 107 blocks, 964 notes, 1,285 drum hits, 39 links. Loos: 225 blocks, 3,459 notes, 5,789 drum hits, 215 links. Both turn
  back into the representation they came from.
- The newest grid detector (`points2.py`) gives the same grids for these two as the representations hold.

Not tried: a real track with a tempo change, because `analyse.py` reads only the first grid point. The blocks can only be as right as the
notes, drums and grid that go in.
