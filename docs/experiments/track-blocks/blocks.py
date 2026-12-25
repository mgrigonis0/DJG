"""A track's 4-beat blocks, worked out from its representation. Nothing is converted or stored again.

    python blocks.py representation.json 7 8                 print blocks 7 to 8
    python blocks.py representation.json 7 8 grid.json       the same with another grid than the one inside

In Python: t = load('representation.json')
    t.rep               the representation, untouched: every note and hit with its analysed second
    t.beat(s)           the beat of the track at a second; t.seconds(b) the way back. Beat 1 is the first real "1"
    t.blocks[7]         block 7 with all that sounds in it
    t.anomalous         the stretches without a sure grid

A block runs 4 beats, from 1 up to 5 (5 is the "1" of the next one). It has
    notes, drums   what starts in it, as in the representation (`time`, `held` in seconds) and with `beat` and `near`; notes also with
                   `length` and `near_length`. `near` is the musical place: 1/8, 1/4, 3/8 (dotted), 1/2, 3/4 (dotted) ..., or 1/6, 1/3,
                   2/3 where a sound plays triplets. A sound less than 1/16 beat before a "1" is listed in the block of that "1".
    ringing        notes from earlier blocks that still sound: which note, from which block, where it ends (None = rings on)
    kind           block: on a grid of the detector. Shorter than 4 beats only where the track ends or a new grid starts.
                   lead_in: before the first real "1", numbered -1, -2 ... backwards.
                   anomalous: in a stretch without a sure grid. The blocks are counted, not heard.
    from_steady    anomalous blocks: -1 is the last one before the grid is steady again, -2 the one before. Where no steady grid
                   follows they are counted on from the one before: 1, 2 ...
    starts_at      the beat it starts on: 1, or later if the stretch begins in the middle of a counted block

An anomalous stretch has `start` and `end` in seconds, and up to two ways to count it:
    back           from the next steady "1" backwards, at its BPM. The blocks above use this one if there is one
    on             from the steady part before it onwards, at its BPM
Each has `bpm`, `beats` (length of the stretch), `ones` (the second of each "1") and how well the drums keep it, 1 = exactly,
0 = as by chance, None = fewer than 4 hits: `fit` for all hits on 1/4 beats, `kick_fit` for kicks on whole beats.
    slip           with both: beats from the nearest "1" of `on` to the steady "1". 0 = the count simply went on"""
import bisect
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
FEWEST = 4                                                                   # hits needed to say how well they fit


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
    def __init__(self, rep, points=None):
        self.rep, self.points = rep, points or rep['grid']
        self.pieces = pieces_of(self.points, rep['duration'])                # empty if the track has no tempo anywhere
        self._seconds, self._beats = [p['start'] for p in self.pieces], [p['beat'] for p in self.pieces]
        self.blocks = self._blocks() if self.pieces else {}
        self.anomalous = self._anomalous()

    def beat(self, s):
        p = self.pieces[max(bisect.bisect_right(self._seconds, s) - 1, 0)]
        return p['beat'] + (s - p['start']) * p['rate']

    def seconds(self, b):
        p = self.pieces[max(bisect.bisect_right(self._beats, b) - 1, 0)]
        return p['start'] + (b - p['beat']) / p['rate']

    def _feels(self, items):
        """items (name, second) -> STRAIGHT or TRIPLET for each"""
        by, out = {}, [0] * len(items)
        for k, (name, s) in enumerate(items):
            p = self.pieces[max(bisect.bisect_right(self._seconds, s) - 1, 0)]
            one = cut(p)[-1][2]                                              # whole numbers are on the grid also after a change of tempo
            by.setdefault(name, []).append((self.beat(s) - one % 1, k))
        for v in by.values():
            v.sort()
            for (_, k), f in zip(v, feel([x for x, _ in v])):
                out[k] = f
        return out

    def _blocks(self):
        every, ones = [], []
        for p in self.pieces:
            cuts = cut(p) if p['end'] - p['start'] > 1e-9 else []
            kind = 'lead_in' if p.get('lead') else 'block' if p['count'] == 'grid' else 'anomalous'
            for k, (a, b, one) in enumerate(cuts):
                every.append(dict(block=0, kind=kind, sure=p['sure'], bpm=p['bpm'], start=self.seconds(a) if a > p['beat'] else p['start'], first_beat=a,
                                  beats=b - a, starts_at=a - one + 1, sounds=[], notes=[], ringing=[], drums=[]))
                if kind == 'anomalous':
                    every[-1]['from_steady'] = k - len(cuts) if p['count'] == 'back' else k + 1
                ones.append(one)
        early = sum(b['kind'] == 'lead_in' for b in every)
        for k, b in enumerate(every):
            b['block'] = k - early + (k >= early)                            # ... -2, -1, 1, 2 ...
        opens = [b['first_beat'] - JUST_BEFORE for b in every]
        home = lambda b: max(bisect.bisect_right(opens, b) - 1, 0)

        def place(i, b, parts):
            """(exact, nearest musical) place inside a block"""
            at = b - ones[i] + 1
            n = near(at, parts)
            if i + 1 < len(every) and n >= every[i + 1]['first_beat'] - ones[i] + 1:       # near the next "1", but not close enough to be on it
                n -= Fraction(1, parts)
            return at, max(n, Fraction(1))

        hits = self.rep['drums']['hits']
        for k, (h, parts) in enumerate(zip(hits, self._feels([(h[1], h[0]) for h in hits]))):
            b = self.beat(h[0])
            i = home(b)
            at, n = place(i, b, parts)
            every[i]['drums'].append(dict(hit_number=k, time=h[0], drum=h[1], level=h[2], beat=at, near=words(n)))
        notes = self.rep['notes']
        for k, (x, parts) in enumerate(zip(notes, self._feels([(x['sound'], x['time']) for x in notes]))):
            b, end = self.beat(x['time']), self.beat(x['time'] + x['held'])
            i, last = home(b), home(end)
            at, n = place(i, b, parts)
            every[i]['notes'].append(dict(x, note_number=k, beat=at, near=words(n), length=end - b,
                                          near_length=words(max(near(end - b, parts), Fraction(1, parts)))))
            if last > i and end <= every[last]['first_beat'] + JUST_BEFORE:  # it ends on the "1", so it does not sound in that block
                last, end = last - 1, None
            for j in range(i + 1, last + 1):
                stop = place(j, end, parts) if j == last and end is not None else None
                every[j]['ringing'].append(dict(note_number=k, from_block=every[i]['block'], ends=stop and stop[0], near_end=stop and words(stop[1])))
        for b in every:
            b['notes'].sort(key=lambda x: x['time'])
            b['drums'].sort(key=lambda x: x['time'])
            b['sounds'] = sorted({x['sound'] for x in b['notes']} | {x['drum'] for x in b['drums']})
        while every and every[0]['kind'] == 'lead_in' and not (every[0]['notes'] or every[0]['drums']):
            every.pop(0)                                                     # silence before the music
        return {b['block']: b for b in every}

    def _anomalous(self):
        out, dur = [], self.rep['duration']
        for i, p in enumerate(self.points):
            if p['bpm'] or p['time'] >= dur:
                continue
            s, e = p['time'], min(self.points[i + 1]['time'], dur) if i + 1 < len(self.points) else dur
            a = dict(start=s, end=e, back=None, on=None, slip=None)
            hits = [h for h in self.rep['drums']['hits'] if s <= h[0] < e]

            def count(q, one):
                """the count of steady point q, one of whose "1"s is at second `one`"""
                rate = q['bpm'] / 60
                at = lambda t: (t - one) * rate
                first, stop = math.ceil(at(s) / BEATS - 1e-6), at(e) / BEATS - 1e-6
                return dict(bpm=q['bpm'], sure=q['sure'], beats=(e - s) * rate, ones=[one + BEATS * k / rate for k in range(first, math.ceil(stop))],
                            fit=fit([4 * at(h[0]) for h in hits]), kick_fit=fit([at(h[0]) for h in hits if h[1] == 'kick']))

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
        b = self.blocks[n]
        print(f"Block {n} ({b['kind']}, {b['beats']:g} beats, from {b['start']:.2f} s, {'sure' if b['sure'] else 'unsure'}"
              + (f", {b['from_steady']} from the steady part)" if 'from_steady' in b else ')'))
        for x in b['notes']:
            print(f"  note  {x['note']:4} {x['sound']:9} starts {x['near']:6} ({x['beat']:.3f})  length {x['near_length']:6} ({x['length']:.3f})")
        for x in b['ringing']:
            print(f"  rings {self.rep['notes'][x['note_number']]['note']:4} from block {x['from_block']}, "
                  + ('through the whole block' if x['ends'] is None else f"ends {x['near_end']} ({x['ends']:.3f})"))
        for x in b['drums']:
            print(f"  drum  {x['drum']:14} {x['near']:6} ({x['beat']:.3f})  {x['level']:+.1f} dB")


def load(path, grid=None):
    with open(path) as f:
        rep = json.load(f)
    points = None
    if grid:
        with open(grid) as f:
            points = json.load(f)
    return Track(rep, points)


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) not in (3, 4):
        sys.exit(__doc__)
    t = load(a[0], a[3] if len(a) == 4 else None)
    for n in range(int(a[1]), int(a[2]) + 1):
        if n in t.blocks:
            t.show(n)
