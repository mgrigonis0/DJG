"""4-beat blocks: references that say which stretch of a track's representation to read. No information of their own.

    python blocks.py representation.json grid.json 10 13          print what is in blocks 10 to 13

There are two layers of information, each in its own file and neither changed here:
    grid             where the beats are: a list of points (time, bpm, sure), from the grid detector
    representation   what sounds: every note and drum hit with its analysed second, and what each sound is like

In Python: t = load('representation.json', 'grid.json')
    t.beat(s)        the beat of the track at a second; t.seconds(b) the way back. Beat 1 is the first real "1"
    t.blocks[10]     the reference: which block, from which second and beat to which
    t.read(10, 13)   what the representation has there
    t.anomalous      the stretches without a sure grid

A block has
    start, end       seconds
    first_beat, beats, bpm, sure
    kind             block: 4 beats on a grid of the detector. Shorter only where the track ends or a new grid starts.
                     lead_in: before the first real "1", numbered -1, -2 ... backwards.
                     anomalous: in a stretch without a sure grid. The blocks are counted, not heard.
    from_steady      anomalous blocks: -1 is the last one before the grid is steady again, -2 the one before. Where no steady grid
                     follows they are counted on from the one before: 1, 2 ...
    starts_at        the beat it starts on: 1, or later if the stretch begins in the middle of a counted block

read() gives
    notes, drums     what starts there, as in the representation (`time`, `held` in seconds), with `block`, `beat` (1 up to 5, which is the "1"
                     of the next block) and `near`; notes also with `length` and `near_length` in beats. `near` is the musical place:
                     1/8, 1/4, 3/8 (dotted), 1/2, 3/4 (dotted) ..., or 1/6, 1/3, 2/3 where a sound plays triplets.
                     A sound less than 1/16 beat before a "1" is listed in the block of that "1".
    ringing          notes that started before and still sound: the note, `until_block` and `until_beat` where it ends
    sounds           what the sounds and drums heard there are like

An anomalous stretch has `start` and `end` in seconds, and up to two ways to count it:
    back             from the next steady "1" backwards, at its BPM. The blocks use this one if there is one
    on               from the steady part before it onwards, at its BPM
Each has `bpm`, `beats` (length of the stretch), `ones` (the second of each "1") and how well what is heard keeps it, 1 = exactly,
0 = as by chance, None = fewer than 4 to go by: `fit` for drum hits and `note_fit` for notes on 1/4 beats, `kick_fit` for kicks on whole
beats. The two can differ: in a breakdown the melody may keep the old count while the drop comes in on a new one.
    slip             with both: beats from the nearest "1" of `on` to the steady "1". 0 = the count simply went on"""
import bisect
import functools
import itertools
import json
import math
import sys
from fractions import Fraction

BEATS = 4
STRAIGHT, TRIPLET = 8, 6                                                     # a beat in eighths or in sixths
LOOSE = .02                                                                  # beats: usual error of a measured start
JUST_BEFORE = 1 / 16                                                         # beats: this close to the next "1" is on it
RARE = 1.                                                                    # cost of a place that is no 1/4 or 1/3 of a beat
SLACK = .1                                                                   # beats: a leftover this small joins the block beside it
FEWEST = 4                                                                   # hits or notes needed to say how well they fit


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


def fit(places):
    """1 = all on whole numbers, 0 = anywhere"""
    return round(sum(math.cos(2 * math.pi * x) for x in places) / len(places), 3) if len(places) >= FEWEST else None


def pieces_of(points, duration):
    """the track in pieces of one tempo: start and end second, first beat, beats per second, where the count comes from"""
    out = []
    for i, p in enumerate(points):
        end = min(points[i + 1]['time'], duration) if i + 1 < len(points) else duration
        if out and p['time'] <= out[-1]['start']:
            raise ValueError('the grid points are not in order of time')
        if p['time'] < end:
            out.append(dict(start=p['time'], end=end, bpm=p['bpm'], sure=p['sure'], count='grid'))
    first = next((i for i, p in enumerate(out) if p['bpm']), None)
    if first is None:
        return []
    lead = out[0]['start'] if first else 0.
    early = dict(start=min(lead, 0.), end=out[first]['start'], bpm=out[first]['bpm'], sure=False, count='back', lead=True)
    out = [early] + out[first:]
    for i, p in enumerate(out):
        if not p['bpm']:
            after = next((q for q in out[i:] if q['bpm']), None)
            p.update(bpm=(after or out[i - 1])['bpm'], count='back' if after else 'on', sure=False)
        p['rate'] = p['bpm'] / 60
        p['beat'] = out[i - 1]['beat'] + (p['start'] - out[i - 1]['start']) * out[i - 1]['rate'] if i else 1 - (p['end'] - p['start']) * p['rate']
    return out


def cut(p):
    """(first beat, last beat, beat of its "1") of each block of a piece"""
    a, b = p['beat'], p['beat'] + (p['end'] - p['start']) * p['rate']
    n = max(math.ceil((b - a - SLACK) / BEATS), 1)
    if p['count'] == 'back':
        marks = [a] + [b - BEATS * k for k in range(n - 1, -1, -1)]
        return [(x, y, y - BEATS) for x, y in zip(marks, marks[1:])]
    marks = [a + BEATS * k for k in range(n)] + [b]
    return [(x, y, x) for x, y in zip(marks, marks[1:])]


class Track:
    def __init__(self, rep, points):
        self.rep, self.points = rep, points
        self.pieces = pieces_of(points, rep['duration'])                     # empty if the track has no tempo anywhere
        self._seconds, self._beats = [p['start'] for p in self.pieces], [p['beat'] for p in self.pieces]
        self._refs = self._cut()
        self.blocks = {b['block']: b for b in self._refs}
        self._opens = [b['first_beat'] - JUST_BEFORE for b in self._refs]
        self.anomalous = self._anomalous()

    def beat(self, s):
        p = self.pieces[max(bisect.bisect_right(self._seconds, s) - 1, 0)]
        return p['beat'] + (s - p['start']) * p['rate']

    def seconds(self, b):
        p = self.pieces[max(bisect.bisect_right(self._beats, b) - 1, 0)]
        return p['start'] + (b - p['beat']) / p['rate']

    def _cut(self):
        out = []
        for p in self.pieces:
            cuts = cut(p) if (p['end'] - p['start']) * p['rate'] > (SLACK if p.get('lead') else 1e-9) else []
            kind = 'lead_in' if p.get('lead') else 'block' if p['count'] == 'grid' else 'anomalous'
            for k, (a, b, one) in enumerate(cuts):
                at = lambda x: p['start'] + (x - p['beat']) / p['rate']
                out.append(dict(block=0, kind=kind, sure=p['sure'], bpm=p['bpm'], start=at(a), end=at(b), first_beat=a, beats=b - a, starts_at=a - one + 1))
                if kind == 'anomalous':
                    out[-1]['from_steady'] = k - len(cuts) if p['count'] == 'back' else k + 1
        early = sum(b['kind'] == 'lead_in' for b in out)
        for k, b in enumerate(out):
            b['block'] = k - early + (k >= early)                            # ... -2, -1, 1, 2 ...
        return out

    def _home(self, b):
        return max(bisect.bisect_right(self._opens, b) - 1, 0)

    def _place(self, i, b, parts):
        """(exact, nearest musical) place inside the block at position i"""
        q = self._refs[i]
        at = b - q['first_beat'] + q['starts_at']
        n = near(at, parts)
        if i + 1 < len(self._refs) and n >= q['starts_at'] + q['beats'] - 1e-6:            # near the next "1", but not close enough to be on it
            n -= Fraction(1, parts)
        return at, max(n, Fraction(1))

    @functools.cached_property
    def _feels(self):
        """STRAIGHT or TRIPLET for each hit and each note, in the order of the representation"""
        def feels(items):
            by, out = {}, [0] * len(items)
            for k, (name, s) in enumerate(items):
                b = self.beat(s)
                q = self._refs[self._home(b)]
                by.setdefault(name, []).append((b - (q['first_beat'] - q['starts_at']) % 1, k))    # whole numbers are on the grid also after a change of tempo
            for v in by.values():
                v.sort()
                for (_, k), f in zip(v, feel([x for x, _ in v])):
                    out[k] = f
            return out
        return feels([(h[1], h[0]) for h in self.rep['drums']['hits']]), feels([(x['sound'], x['time']) for x in self.rep['notes']])

    def read(self, first, last=None):
        """what the representation has in blocks first to last"""
        lo, hi = (self._refs.index(self.blocks[n]) for n in (first, first if last is None else last))
        out = dict(blocks=self._refs[lo:hi + 1], notes=[], ringing=[], drums=[])
        for k, (h, parts) in enumerate(zip(self.rep['drums']['hits'], self._feels[0])):
            b = self.beat(h[0])
            i = self._home(b)
            if lo <= i <= hi:
                at, n = self._place(i, b, parts)
                out['drums'].append(dict(hit_number=k, block=self._refs[i]['block'], time=h[0], drum=h[1], level=h[2], beat=at, near=words(n)))
        for k, (x, parts) in enumerate(zip(self.rep['notes'], self._feels[1])):
            b, end = self.beat(x['time']), self.beat(x['time'] + x['held'])
            i = self._home(b)
            if lo <= i <= hi:
                at, n = self._place(i, b, parts)
                out['notes'].append(dict(x, note_number=k, block=self._refs[i]['block'], beat=at, near=words(n), length=end - b,
                                         near_length=words(max(near(end - b, parts), Fraction(1, parts)))))
            elif i < lo and end > self._refs[lo]['first_beat'] + JUST_BEFORE:              # ending on the "1" is not sounding in the block
                j = self._home(end)
                at, n = self._place(j, end, parts)
                out['ringing'].append(dict(x, note_number=k, block=self._refs[i]['block'], until_block=self._refs[j]['block'], until_beat=at, until_near=words(n)))
        for v in (out['notes'], out['drums'], out['ringing']):
            v.sort(key=lambda x: x['time'])
        heard = {x['sound'] for x in out['notes'] + out['ringing']}, {x['drum'] for x in out['drums']}
        out['sounds'] = [s for v, h in zip((self.rep['sounds'], self.rep['drums']['sounds']), heard) for s in v if s['id'] in h]
        return out

    def _anomalous(self):
        out, dur = [], self.rep['duration']
        for i, p in enumerate(self.points):
            if p['bpm'] or p['time'] >= dur:
                continue
            s, e = p['time'], min(self.points[i + 1]['time'], dur) if i + 1 < len(self.points) else dur
            a = dict(start=s, end=e, back=None, on=None, slip=None)
            hits = [h for h in self.rep['drums']['hits'] if s <= h[0] < e]
            notes = [x['time'] for x in self.rep['notes'] if s <= x['time'] < e]

            def count(q, one):
                """the count of steady point q, one of whose "1"s is at second `one`"""
                rate = q['bpm'] / 60
                at = lambda t: (t - one) * rate
                first, stop = math.ceil(at(s) / BEATS - 1e-6), at(e) / BEATS - 1e-6
                return dict(bpm=q['bpm'], sure=q['sure'], beats=(e - s) * rate, ones=[one + BEATS * k / rate for k in range(first, math.ceil(stop))],
                            fit=fit([4 * at(h[0]) for h in hits]), note_fit=fit([4 * at(n) for n in notes]), kick_fit=fit([at(h[0]) for h in hits if h[1] == 'kick']))

            if i + 1 < len(self.points) and self.points[i + 1]['bpm'] and self.points[i + 1]['time'] < dur:
                a['back'] = count(self.points[i + 1], e)
            if i and self.points[i - 1]['bpm']:
                q = self.points[i - 1]
                a['on'] = count(q, q['time'])
                if a['back']:
                    a['slip'] = ((e - q['time']) * q['bpm'] / 60 + BEATS / 2) % BEATS - BEATS / 2
            out.append(a)
        return out

    def show(self, n):
        b, r = self.blocks[n], self.read(n)
        print(f"Block {n} ({b['kind']}, {b['beats']:g} beats, {b['start']:.2f} to {b['end']:.2f} s, {b['bpm']:g} BPM, {'sure' if b['sure'] else 'unsure'}"
              + (f", {b['from_steady']} from the steady part)" if 'from_steady' in b else ')'))
        for x in r['notes']:
            print(f"  note  {x['note']:4} {x['sound']:9} starts {x['near']:6} ({x['beat']:.3f})  length {x['near_length']:6} ({x['length']:.3f})")
        for x in r['ringing']:
            print(f"  rings {x['note']:4} from block {x['block']} until block {x['until_block']}, {x['until_near']} ({x['until_beat']:.3f})")
        for x in r['drums']:
            print(f"  drum  {x['drum']:14} {x['near']:6} ({x['beat']:.3f})  {x['level']:+.1f} dB")


def load(representation, grid):
    with open(representation) as f, open(grid) as g:
        return Track(json.load(f), json.load(g))


if __name__ == '__main__':
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    t = load(*sys.argv[1:3])
    for n in range(int(sys.argv[3]), int(sys.argv[-1]) + 1):
        if n in t.blocks:
            t.show(n)
