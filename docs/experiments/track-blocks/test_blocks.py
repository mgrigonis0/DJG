"""python test_blocks.py [representation.json ...]    made-up cases, then the round trip on real representations"""
import json
import random
import sys

from blocks import Grid, Track, fraction, in_beats


def rep(points, notes=(), hits=(), duration=60.):
    return dict(format='track-representation 0.3', duration=duration, grid=points,
                drums=dict(band_edges_hz=[], sounds=[], hits=[[t, 'kick', 0.] for t in hits]), sounds=[],
                notes=[dict(sound='sound_A', time=t, held=h, attack_ms=None, pitch=30, hz=46.2, note='F#1', db=-12., sure=True) for t, h in notes])


def point(t, bpm, sure=True):
    return dict(time=t, bpm=bpm, sure=sure and bpm is not None)


def check(r, points=None):
    """nothing lost, nothing twice, back to the same seconds, and the links are exactly the blocks a note sounds in"""
    d = json.loads(json.dumps(in_beats(r, points)))
    t = Track(d)
    back = t.representation()
    key = lambda x: (x['time'], x['pitch'], x['sound'], x['db'], x['held'])
    old, new = sorted(r['notes'], key=key), sorted(back['notes'], key=key)
    assert len(old) == len(new) and len(r['drums']['hits']) == len(back['drums']['hits'])
    worst = 0.
    for a, b in zip(old, new):
        assert {k: v for k, v in a.items() if k not in ('time', 'held')} == {k: v for k, v in b.items() if k not in ('time', 'held')}
        worst = max(worst, abs(a['time'] - b['time']), abs(a['held'] - b['held']))
    for a, b in zip(sorted(r['drums']['hits']), sorted(back['drums']['hits'])):
        assert a[1:] == b[1:]
        worst = max(worst, abs(a[0] - b[0]))
    assert worst < .0011, worst                                              # seconds; `held` is rounded to 1 ms
    assert abs(back['duration'] - r['duration']) < .0011
    assert {k: v for k, v in r.items() if k not in ('notes', 'drums', 'grid', 'duration')} == {k: v for k, v in back.items() if k not in ('notes', 'drums', 'grid', 'duration')}
    bs = [b for n, b in t.blocks.items() if n]
    assert sorted(x['note_number'] for b in t.blocks.values() for x in b['notes']) == list(range(len(old)))
    assert sum(len(b['drums']) for b in t.blocks.values()) == len(r['drums']['hits'])
    assert [b['block'] for b in bs] == list(range(1, len(bs) + 1)) and bs[0]['first_beat'] == 1
    for a, b in zip(bs, bs[1:]):
        assert abs(a['first_beat'] + a['beats'] - b['first_beat']) < 2e-5
    links = {(x['note_number'], b['block']) for b in bs for x in b['ringing']}
    assert len(links) == sum(len(b['ringing']) for b in bs)
    for b in t.blocks.values():
        for x in b['notes']:
            s = d['notes'][x['note_number']]['beat']
            for c in bs:
                if c['block'] > b['block']:
                    inside = s + x['length'] - c['first_beat']               # beats it reaches into the block
                    if abs(inside) > .1:
                        assert ((x['note_number'], c['block']) in links) == (inside > 0), (x, c['block'])
        for x in b['notes'] + b['drums']:
            assert abs(float(fraction(x['near'])) - x['beat']) <= 1 / 8
            if b['kind'] == 'block':
                assert 1 <= fraction(x['near']) < 5.2
    return t, worst


def made_up():
    half = [point(10., 120.)]                                                # half a second per beat
    t, _ = check(rep(half, [(10 + 27 * .5, 1.5)], [9.99, 10., 10.25, 12.]))
    b7, b8 = t.blocks[7], t.blocks[8]
    assert (b7['notes'][0]['near'], b7['notes'][0]['near_length']) == ('4', '3')
    assert b8['ringing'] == [dict(note_number=0, from_block=7, ends=3., near_end='3')]        # the example given to Martynas
    assert [h['near'] for h in t.blocks[1]['drums']] == ['1', '1', '1 1/2'] and t.blocks[1]['drums'][0]['beat'] == .98
    assert t.blocks[2]['drums'][0]['near'] == '1' and 0 not in t.blocks

    t, _ = check(rep(half, [(10., 9.), (12., 2.)]))                          # rings through blocks; ends exactly on a "1"
    assert [x['ends'] for n in range(2, 6) for x in t.blocks[n]['ringing'] if x['note_number'] == 0] == [None, None, None, 3]
    assert [x['note_number'] for x in t.blocks[2]['ringing']] == [0]
    t, _ = check(rep(half, [(10., 2.)]))
    assert t.blocks[2]['ringing'] == []

    t, _ = check(rep(half, [(8., 3.)], [9.5]))                               # before the first "1"
    assert t.blocks[0]['kind'] == 'lead_in' and t.blocks[0]['drums'][0]['beat'] == 0 and t.blocks[1]['ringing'][0]['near_end'] == '3'

    third = .5 / 3                                                           # triplets, dotted, and both at once in two sounds
    t, _ = check(rep(half, [(10 + k * third, third) for k in range(12)], [10, 10.375, 10.5, 10.875, 11.1875]))
    assert [x['near'] for x in t.blocks[1]['notes'][:5]] == ['1', '1 1/3', '1 2/3', '2', '2 1/3']
    assert {x['near_length'] for x in t.blocks[1]['notes']} == {'1/3'}
    assert [x['near'] for x in t.blocks[1]['drums']] == ['1', '1 3/4', '2', '2 3/4', '3 3/8']

    t, _ = check(rep(half, hits=[10, 10.5, 11.16, 11.5]))                    # one late hit does not make triplets
    assert t.blocks[1]['drums'][2]['near'] == '3 3/8'

    change = [point(0., 120.), point(9., 100.)]                              # new tempo after 4.5 blocks
    t, _ = check(rep(change, [(8., 2.2)], [9., 9.6]))
    assert t.blocks[5]['beats'] == 2 and t.blocks[6]['first_beat'] == 19 and t.blocks[6]['drums'][1]['near'] == '2'
    assert abs(t.spans()[0][1] - t.spans()[0][0] - 4) < 1e-4                 # 2 beats at 120 and 2 at 100

    t, _ = check(rep([point(0., None), point(4., 120.), point(20., None), point(27.3, 125.), point(50., 125.1)], [(19., 10.)], [1., 21., 28.]))
    assert [b['kind'] for b in t.blocks.values()][:2] == ['lead_in', 'block'] and sum(b['kind'] == 'anomalous' for b in t.blocks.values()) == 1

    rnd = random.Random(1)
    for _ in range(300):
        s, ps = rnd.uniform(0, 5), []
        while s < 55:
            ps.append(point(round(s, 3), None if ps and ps[-1]['bpm'] and rnd.random() < .3 else round(rnd.uniform(70, 180), 3)))
            s += rnd.uniform(2, 30)
        check(rep(ps, [(round(rnd.uniform(0, 58), 4), round(rnd.uniform(.03, 2 if rnd.random() < .8 else 20), 3)) for _ in range(40)],
                  [round(rnd.uniform(0, 59), 4) for _ in range(40)]))

    noisy = [round(10 + .5 * (b + p) + rnd.gauss(0, .006), 4) for b in range(80) for p in (0, 1 / 3, 2 / 3)]
    t, _ = check(rep(half, hits=noisy))
    n = sum(fraction(h['near']).denominator == 3 for b in t.blocks.values() for h in b['drums'])
    print(f'made-up cases right; triplets played 6 ms loose: {n} of 160 read as triplets')


if __name__ == '__main__':
    made_up()
    for f in sys.argv[1:]:
        with open(f) as h:
            r = json.load(h)
        t, worst = check(r)
        trip = sum(fraction(h['near']).denominator in (3, 6) for b in t.blocks.values() for h in b['drums'] + b['notes'])
        print(f"{f}: {len(t.blocks.values())} blocks, all {len(r['notes'])} notes and {len(r['drums']['hits'])} hits there, at most {worst * 1000:.2f} ms off, "
              f"{sum(len(b['ringing']) for b in t.blocks.values())} links, {trip} places in triplets")
