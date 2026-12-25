"""Representation + grid -> the track in beats (JSON), and from that its 4-beat blocks. Also the way back.

    python blocks.py representation.json track.json [grid.json]     grid.json: use this grid instead of the one inside
    python blocks.py --back track.json representation.json          turn beats into seconds again
    python blocks.py --show track.json 7 8                          print blocks 7 to 8

In Python: t = load('track.json'); t.blocks[7] is block 7 with all that sounds in it; t.spans() lists every note with its start and end.

The file holds each fact once and nothing that can be worked out:
  grid     the only place with seconds. Beat 1 is the track's first real "1"; beats are counted on from there without a gap.
  sounds   what each synth is like, and under `drums` what each drum is like.
  notes    in order of start: `beat` (exact), `length` in beats, and all else the representation knows. The end is beat + length.
  hits     in order of start: [beat, drum, level].

Worked out on loading (class Track), so it can never disagree with the facts:
  blocks   cut every 4 beats. Beats inside a block run from 1 up to 5 (5 is the "1" of the next one). A sound less than 1/16 beat
           before the "1" opens the new block, at beat 0.99 or so.
  ringing  in every later block a note rings into: which note, from which block, and where it ends (None = rings on).
  near     the musical place or length: exact fractions of a beat, 1/8, 1/4, 3/8 (dotted), 1/2, 3/4 (dotted) ..., or 1/6, 1/3,
           2/3 where a sound plays triplets.

Blocks have a `kind`:
  block      4 beats. Shorter only where the track ends or a new grid starts.
  lead_in    number 0: everything before the first real "1", counted back in the first tempo: beat 0, -1, -2 ...
  anomalous  a stretch without a sure grid. Not cut up; it counts on in the tempo before it, so that places can still be given."""
import bisect
import itertools
import json
import math
import sys
from fractions import Fraction

FORMAT = 'track-in-beats 0.2'
BEATS = 4
STRAIGHT, TRIPLET = 8, 6                                                     # a beat in eighths or in sixths
LOOSE = .02                                                                  # beats: usual error of a measured start
JUST_BEFORE = 1 / 16                                                         # beats: this close to the next "1" is on it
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


def in_beats(rep, points=None):
    """the representation with every place and length in beats"""
    points = [dict(p) for p in (points or rep['grid'])]
    grid = Grid(points)
    if grid.beat(rep['duration']) <= 1:
        raise ValueError('the first "1" is after the end of the track')
    notes = []
    for x in sorted(rep['notes'], key=lambda x: x['time']):
        a = grid.beat(x['time'])
        notes.append(dict(beat=beats(a), length=beats(grid.beat(x['time'] + x['held']) - a), **{k: v for k, v in x.items() if k not in ('time', 'held')}))
    hits = [[beats(grid.beat(t)), *rest] for t, *rest in sorted(rep['drums']['hits'], key=lambda h: h[0])]
    kept = {k: v for k, v in rep.items() if k not in ('format', 'duration', 'grid', 'drums', 'notes')}
    return dict(format=FORMAT, made_from=rep['format'], duration_beats=beats(grid.beat(rep['duration']) - 1), grid=points,
                drums={k: v for k, v in rep['drums'].items() if k != 'hits'}, **kept, notes=notes, hits=hits)


class Track:
    """the facts in `d`, and the blocks worked out from them: blocks[number]"""

    def __init__(self, d):
        self.d, self.grid = d, Grid(d['grid'])
        self.blocks = self._blocks()

    def spans(self):
        """every note as (start beat, end beat, note), in order of start"""
        return [(x['beat'], x['beat'] + x['length'], x) for x in self.d['notes']]

    def _feels(self, items):
        """items (name, beat), in order -> STRAIGHT or TRIPLET for each"""
        by, out = {}, [0] * len(items)
        for k, (name, b) in enumerate(items):
            by.setdefault(name, []).append((self.grid.on_beat(b), k))
        for v in by.values():
            v.sort()
            for (_, k), f in zip(v, feel([x for x, _ in v])):
                out[k] = f
        return out

    def _blocks(self):
        notes, hits = self.d['notes'], self.d['hits']
        cuts = cut(self.grid, 1 + self.d['duration_beats'])
        starts = [b['first_beat'] for b in cuts]
        opens = [s - JUST_BEFORE for s in starts]
        lead = beats(self.grid.beat(0.))
        every = [dict(block=0, kind='lead_in', first_beat=lead, beats=beats(1 - lead), sure=False)]
        every += [dict(b, block=n, first_beat=beats(b['first_beat']), beats=beats(b['beats'])) for n, b in enumerate(cuts, 1)]
        for b in every:
            b.update(sounds=[], notes=[], ringing=[], drums=[])

        def place(i, b, parts):
            """(exact, nearest musical) place inside block i"""
            if i == 0:
                return b, near(b, parts)
            at = b - starts[i - 1] + 1
            n = near(at, parts)
            if i < len(starts) and n >= starts[i] - starts[i - 1] + 1:       # a triplet place, but not close enough to be the next "1"
                n -= Fraction(1, parts)
            return beats(at), max(n, Fraction(1))

        for (b, drum, level), parts in zip(hits, self._feels([(h[1], h[0]) for h in hits])):
            i = bisect.bisect_right(opens, b)
            at, n = place(i, b, parts)
            every[i]['drums'].append(dict(beat=at, near=words(n), drum=drum, level=level))
        for k, (x, parts) in enumerate(zip(notes, self._feels([(x['sound'], x['beat']) for x in notes]))):
            i = bisect.bisect_right(opens, x['beat'])
            at, n = place(i, x['beat'], parts)
            every[i]['notes'].append(dict(x, note_number=k, beat=at, near=words(n), near_length=words(max(near(x['length'], parts), Fraction(1, parts)))))
            end = x['beat'] + x['length']
            for j in range(i + 1, len(every)):
                if end <= starts[j - 1] + JUST_BEFORE:                       # it ends on the "1", so it does not sound in this block
                    break
                stop = place(j, end, parts) if j == len(starts) or end <= starts[j] + JUST_BEFORE else None
                through = j < len(starts) and end > opens[j]
                every[j]['ringing'].append(dict(note_number=k, from_block=i, ends=None if through else stop[0], near_end=None if through else words(stop[1])))
        for b in every:
            b['sounds'] = sorted({x['sound'] for x in b['notes']} | {x['drum'] for x in b['drums']})
        return {b['block']: b for b in every if b['block'] or b['notes'] or b['drums']}

    def representation(self):
        """the representation this was made from, in seconds"""
        d, g = self.d, self.grid
        notes = []
        for a, b, x in self.spans():
            s = g.seconds(a)
            notes.append(dict(sound=x['sound'], time=round(s, 4), held=round(g.seconds(b) - s, 3),
                              **{k: v for k, v in x.items() if k not in ('beat', 'length', 'sound')}))
        hits = [[round(g.seconds(b), 4), *rest] for b, *rest in d['hits']]
        kept = {k: v for k, v in d.items() if k not in ('format', 'made_from', 'duration_beats', 'grid', 'drums', 'notes', 'hits')}
        return dict(format=d['made_from'], duration=round(g.seconds(1 + d['duration_beats']), 3), grid=d['grid'],
                    drums=dict(d['drums'], hits=hits), **kept, notes=notes)

    def show(self, n):
        b = self.blocks[n]
        print(f"Block {n} ({b['kind']}, {b['beats']:g} beats, {'sure' if b['sure'] else 'unsure'})")
        for x in b['notes']:
            print(f"  note  {x['note']:4} {x['sound']:9} starts {x['near']:6} ({x['beat']:.3f})  length {x['near_length']:6} ({x['length']:.3f})")
        for x in b['ringing']:
            print(f"  rings {self.d['notes'][x['note_number']]['note']:4} from block {x['from_block']}, "
                  + ('through the whole block' if x['ends'] is None else f"ends {x['near_end']} ({x['ends']:.3f})"))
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
        d = in_beats(rep, points)
        save(d, a[1])
        print(len(Track(d).blocks), 'blocks,', len(d['notes']), 'notes,', len(d['hits']), 'drum hits')
    else:
        sys.exit(__doc__)
