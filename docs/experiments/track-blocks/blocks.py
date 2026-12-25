"""Representation + grid -> the track as 4-beat blocks (JSON), every place and length in beats. Also the way back.

    python blocks.py representation.json blocks.json [grid.json]     grid.json: use this grid instead of the one inside
    python blocks.py --back blocks.json representation.json          turn beats into seconds again
    python blocks.py --show blocks.json 7 8                          print blocks 7 to 8

In Python: load('blocks.json') gives a Track; track.spans() lists every note with its start and end beat.

- Only `grid` holds seconds. Beat 1 is the track's first real "1", and beats are counted on from there without a gap.
- A block is cut every 4 beats. Inside a block the beats run from 1 up to 5 (5 is the "1" of the next block).
- A sound has `beat`, its exact place, and `near`, the nearest musical place ("4 1/4"). Notes have `length` and `near_length`
  in the same way. The end of a note is not stored: it is start + length.
- Musical places are exact fractions of a beat: 1/8, 1/4, 3/8 (dotted), 1/2, 3/4 (dotted) ..., or 1/6, 1/3, 2/3 where a sound
  plays triplets.
- A sound belongs to the block its `near` place is in. A kick played 5 ms before the "1" opens the new block, at beat 0.99.
- A note is stored once, where it starts. Every later block it rings into has a link to it in `ringing`.
- The sounds themselves (what a kick or a synth is like) are stored once per track; blocks name them.

Blocks have a `kind`:
  block      4 beats. Shorter only where the track ends or a new grid starts.
  lead_in    number 0: everything before the first real "1", counted back in the first tempo.
  anomalous  a stretch without a sure grid. Not cut up; it counts on in the tempo before it, so that places can still be given."""
import bisect
import itertools
import json
import math
import sys
from fractions import Fraction

FORMAT = 'track-blocks 0.1'
BEATS = 4
STRAIGHT, TRIPLET = 8, 6                                                     # a beat in eighths or in sixths
LOOSE = .02                                                                  # beats: usual error of a measured start
RARE = 1.                                                                    # cost of a place that is no 1/4 or 1/3 of a beat
SLACK = .1                                                                   # beats: a leftover this small joins the block before it


def near(x, parts):
    """the musical place nearest to a beat position"""
    return Fraction(round(x * parts), parts)


def misfit(x, parts):
    n = near(x, parts)
    return min(((x - n) / LOOSE) ** 2, 9) + (RARE if n.denominator > 4 else 0)


def feel(places):
    """STRAIGHT or TRIPLET for each place of one drum or sound (sorted). 1/3 and 3/8 are only 1/24 of a beat apart, less than
    a single start can tell, so everything the same sound plays within a beat of it decides together. One start alone, or a tie, is straight."""
    cost = [misfit(x, STRAIGHT) - misfit(x, TRIPLET) for x in places]        # above 0: triplets fit better
    total = [0., *itertools.accumulate(cost)]
    out = []
    for x in places:
        a, b = bisect.bisect_left(places, x - 1.1), bisect.bisect_right(places, x + 1.1)
        seen = {near(y, TRIPLET) for y, c in zip(places[a:b], cost[a:b]) if c > 1}
        out.append(TRIPLET if len(seen) > 1 and total[b] - total[a] > 4 else STRAIGHT)
    return out


def words(f):
    """Fraction -> '4 1/4'"""
    whole = math.floor(f)
    rest = f - whole
    return str(whole) if not rest else f'{whole} {rest}' if whole else str(rest)


def fraction(s):
    """'4 1/4' -> Fraction"""
    return sum(map(Fraction, s.split()))


def beats(x):
    return round(float(x), 5)


class Grid:
    """seconds <-> beats, over all tempo changes. Pieces: (from second, from beat, beats per second, sure, anomalous)"""

    def __init__(self, points):
        real = [p for p in points if p['bpm']]
        if not real:
            raise ValueError('the grid has no tempo anywhere, so the track has no beats to count in')
        self.pieces = []
        for p in points[points.index(real[0]):]:
            if self.pieces:
                s, b, rate = self.pieces[-1][:3]
                if p['time'] <= s:
                    raise ValueError('the grid points are not in order of time')
                b, rate = b + (p['time'] - s) * rate, p['bpm'] / 60 if p['bpm'] else rate
            else:
                b, rate = 1., p['bpm'] / 60
            self.pieces.append((p['time'], b, rate, p['sure'], not p['bpm']))
        self.seconds_at = [p[0] for p in self.pieces]
        self.beat_at = [p[1] for p in self.pieces]

    def beat(self, s):
        t0, b0, rate = self.pieces[max(bisect.bisect_right(self.seconds_at, s) - 1, 0)][:3]
        return b0 + (s - t0) * rate

    def on_beat(self, b):
        """the same beat, counted so that whole numbers are on the grid also after a change of tempo"""
        b0 = self.beat_at[max(bisect.bisect_right(self.beat_at, b) - 1, 0)]
        return b - b0 % 1

    def seconds(self, b):
        t0, b0, rate = self.pieces[max(bisect.bisect_right(self.beat_at, b) - 1, 0)][:3]
        return t0 + (b - b0) / rate


def cut(grid, end):
    """the empty blocks, from beat 1 to the end of the track"""
    out = []
    for i, (_, b0, _, sure, anomalous) in enumerate(grid.pieces):
        b1 = min(grid.beat_at[i + 1] if i + 1 < len(grid.pieces) else end, end)
        if b1 <= b0:
            break
        if anomalous:
            marks = [b0, b1]
        else:
            n = max(math.ceil((b1 - b0 - SLACK) / BEATS), 1)
            marks = [b0 + BEATS * k for k in range(n)] + [b1]
            if abs(marks[-1] - marks[-2] - BEATS) < 1e-6:                    # rounding of the seconds
                marks[-1] = marks[-2] + BEATS
        for a, b in zip(marks, marks[1:]):
            out.append(dict(kind='anomalous' if anomalous else 'block', first_beat=a, beats=b - a, sure=bool(sure and not anomalous)))
    return out


def to_blocks(rep, points=None):
    points = [dict(p) for p in (points or rep['grid'])]
    grid = Grid(points)
    blocks = cut(grid, grid.beat(rep['duration']))
    if not blocks:
        raise ValueError('the first "1" is after the end of the track')
    starts = [b['first_beat'] for b in blocks]
    lead = grid.beat(0.)
    zero = dict(kind='lead_in', first_beat=lead, beats=1. - lead, sure=False)

    def home(b, parts):
        """(number of the block, exact place in it, nearest place in it) of a beat of the track"""
        i = max(bisect.bisect_right(starts, b) - 1, 0)
        if i + 1 < len(blocks) and near(b - starts[i + 1] + 1, parts) >= 1:         # just before a "1"
            i += 1
        at = b - starts[i] + 1
        if i == 0 and near(at, parts) < 1:
            return 0, b, near(b, parts)                                             # lead-in: the track's own count, 0, -1, -2 ...
        return i + 1, at, near(at, parts)

    for b in [zero] + blocks:
        b.update(notes=[], drums=[], ringing=[])
    every = [zero] + blocks

    def feels(items):
        """items (name, second), in order of time -> STRAIGHT or TRIPLET for each"""
        by, out = {}, [0] * len(items)
        for k, (name, t) in enumerate(items):
            by.setdefault(name, []).append((grid.on_beat(grid.beat(t)), k))
        for v in by.values():
            v.sort()
            for (_, k), f in zip(v, feel([x for x, _ in v])):
                out[k] = f
        return out

    hits = sorted(rep['drums']['hits'], key=lambda h: h[0])
    for (t, drum, level), parts in zip(hits, feels([(h[1], h[0]) for h in hits])):
        i, at, n = home(grid.beat(t), parts)
        every[i]['drums'].append(dict(beat=beats(at), near=words(n), drum=drum, level=level))

    played = sorted(rep['notes'], key=lambda x: x['time'])
    for k, (x, parts) in enumerate(zip(played, feels([(x['sound'], x['time']) for x in played])), 1):
        a, b = grid.beat(x['time']), grid.beat(x['time'] + x['held'])
        i, at, n = home(a, parts)
        note = dict(id=k, beat=beats(at), near=words(n), length=beats(b - a), near_length=words(max(near(b - a, parts), Fraction(1, parts))))
        note.update((key, v) for key, v in x.items() if key not in ('time', 'held'))
        every[i]['notes'].append(note)
        last, end, stop = home(b, parts)
        if stop <= 1 and last > i:                                           # it ends on the "1", so it does not sound in that block
            last -= 1
        for j in range(i + 1, last + 1):
            link = dict(note=k, from_block=i)
            if j < last or stop <= 1:
                link['ends'] = None                                          # sounds through the whole block
            else:
                link.update(ends=beats(end), near_end=words(stop))
            every[j]['ringing'].append(link)

    out = []
    for n, b in enumerate(every):
        if n == 0 and not (b['notes'] or b['drums']):
            continue
        b['sounds'] = sorted({x['sound'] for x in b['notes']} | {x['drum'] for x in b['drums']})
        out.append(dict(block=n, kind=b['kind'], first_beat=beats(b['first_beat']), beats=beats(b['beats']), sure=b['sure'],
                        sounds=b['sounds'], notes=b['notes'], ringing=b['ringing'], drums=b['drums']))
    kept = {k: v for k, v in rep.items() if k not in ('format', 'duration', 'grid', 'drums', 'notes')}
    return dict(format=FORMAT, made_from=rep['format'], duration_beats=beats(grid.beat(rep['duration']) - 1), grid=points,
                drums={k: v for k, v in rep['drums'].items() if k != 'hits'}, **kept, blocks=out)


class Track:
    """reads the blocks: places on the beat count of the whole track"""

    def __init__(self, d):
        self.d, self.grid = d, Grid(d['grid'])
        self.blocks = {b['block']: b for b in d['blocks']}

    def start(self, block, x):
        """beat of the track on which a note or hit of this block starts"""
        return x['beat'] if block['kind'] == 'lead_in' else block['first_beat'] + x['beat'] - 1

    def spans(self):
        """every note as (start beat, end beat, note), in order"""
        out = []
        for b in self.d['blocks']:
            for x in b['notes']:
                s = self.start(b, x)
                out.append((s, s + x['length'], x))
        return sorted(out, key=lambda s: (s[0], s[2]['id']))

    def representation(self):
        """the representation this was made from, in seconds"""
        d, g = self.d, self.grid
        notes = []
        for a, b, x in self.spans():
            s = g.seconds(a)
            n = dict(sound=x['sound'], time=round(s, 4), held=round(g.seconds(b) - s, 3))
            n.update((k, v) for k, v in x.items() if k not in ('id', 'beat', 'near', 'length', 'near_length', 'sound'))
            notes.append(n)
        hits = sorted(([round(g.seconds(self.start(b, h)), 4), h['drum'], h['level']] for b in d['blocks'] for h in b['drums']),
                      key=lambda h: h[0])
        kept = {k: v for k, v in d.items() if k not in ('format', 'made_from', 'duration_beats', 'grid', 'drums', 'blocks')}
        return dict(format=d['made_from'], duration=round(g.seconds(1 + d['duration_beats']), 3), grid=d['grid'],
                    drums=dict(d['drums'], hits=hits), **kept, notes=notes)

    def show(self, n):
        b = self.blocks[n]
        print(f"Block {n} ({b['kind']}, {b['beats']:g} beats, {'sure' if b['sure'] else 'unsure'})")
        names = {x['id']: x['note'] for c in self.d['blocks'] for x in c['notes']}
        for x in b['notes']:
            print(f"  note  {x['note']:4} {x['sound']:9} starts {x['near']:6} ({x['beat']:.3f})  length {x['near_length']:6} ({x['length']:.3f})")
        for x in b['ringing']:
            print(f"  rings {names[x['note']]:4} from block {x['from_block']}, " + ('through the whole block' if x['ends'] is None else f"ends {x['near_end']} ({x['ends']:.3f})"))
        for x in b['drums']:
            print(f"  drum  {x['drum']:14} {x['near']:6} ({x['beat']:.3f})  {x['level']:+.1f} dB")


def load(path):
    with open(path) as f:
        return Track(json.load(f))


def save(d, path):
    with open(path, 'w') as f:
        json.dump(d, f, separators=(',', ':'))


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == '--back':
        save(load(a[1]).representation(), a[2])
    elif len(a) in (3, 4) and a[0] == '--show':
        t = load(a[1])
        for n in range(int(a[2]), int(a[-1]) + 1):
            t.show(n)
    elif len(a) in (2, 3) and not a[0].startswith('--'):
        with open(a[0]) as f:
            rep = json.load(f)
        points = None
        if len(a) == 3:
            with open(a[2]) as f:
                points = json.load(f)
        d = to_blocks(rep, points)
        save(d, a[1])
        print(len(d['blocks']), 'blocks,', sum(len(b['notes']) for b in d['blocks']), 'notes,', sum(len(b['drums']) for b in d['blocks']), 'drum hits')
    else:
        sys.exit(__doc__)
