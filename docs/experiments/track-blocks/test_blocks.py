"""python test_blocks.py [representation.json grid.json ...]    made-up cases, then real tracks, also with part of their grid hidden"""
import copy
import json
import random
import sys

from blocks import Track, fraction


def rep(points, notes=(), hits=(), duration=60.):
    return dict(format='track-representation 0.3', duration=duration, grid=points,
                drums=dict(band_edges_hz=[], sounds=[], hits=[[t, 'kick', 0.] for t in hits]), sounds=[],
                notes=[dict(sound='sound_A', time=t, held=h, attack_ms=None, pitch=30, hz=46.2, note='F#1', db=-12., sure=True) for t, h in notes])


def point(t, bpm, sure=True):
    return dict(time=t, bpm=bpm, sure=sure and bpm is not None)


def check(r, points=None):
    """the representation untouched, each note and hit in exactly one block, and links in exactly the blocks a note sounds in"""
    before = copy.deepcopy(r)
    t = Track(r, points or r['grid'])
    bs = [dict(b, **{k: v for k, v in t.read(n).items() if k != 'blocks'}) for n, b in t.blocks.items()]
    t.full = {b['block']: b for b in bs}
    assert t.rep == before
    for _ in range(3):                                                       # a longer stretch is its blocks together
        i, j = sorted(random.Random(len(bs)).choices(range(len(bs)), k=2))
        some = t.read(bs[i]['block'], bs[j]['block'])
        for k in ('notes', 'drums'):
            assert sorted(map(str, some[k])) == sorted(str(x) for b in bs[i:j + 1] for x in b[k])
        assert some['ringing'] == bs[i]['ringing']
    assert sorted(x['note_number'] for b in bs for x in b['notes']) == list(range(len(r['notes'])))
    assert sorted(x['hit_number'] for b in bs for x in b['drums']) == list(range(len(r['drums']['hits'])))
    for b in bs:
        for x in b['notes']:
            assert {k: x[k] for k in r['notes'][0]} == r['notes'][x['note_number']]
        for x in b['drums']:
            assert [x['time'], x['drum'], x['level']] == r['drums']['hits'][x['hit_number']]
        for x in b['notes'] + b['drums']:
            assert b['starts_at'] - .1001 <= x['beat'] < b['starts_at'] + b['beats'] + .001 and abs(float(fraction(x['near'])) - x['beat']) <= 1 / 8
            assert abs(t.seconds(t.beat(x['time'])) - x['time']) < 1e-9
        assert .0999 < b['beats'] < 4.1001 or len(bs) < 3 or b['kind'] != 'block' or b is bs[-1], b
    assert [b['block'] for b in bs if b['block'] > 0] == list(range(1, len([b for b in bs if b['block'] > 0]) + 1)) and abs(t.blocks[1]['first_beat'] - 1) < 1e-9
    for a, b in zip(bs, bs[1:]):
        assert abs(a['first_beat'] + a['beats'] - b['first_beat']) < 1e-6
    links = {(x['note_number'], b['block']) for b in bs for x in b['ringing']}
    assert len(links) == sum(len(b['ringing']) for b in bs)
    for i, b in enumerate(bs):
        for x in b['notes']:
            for c in bs[i + 1:]:
                inside = t.beat(x['time'] + x['held']) - c['first_beat']     # beats it reaches into the block
                assert ((x['note_number'], c['block']) in links) == (inside > .0625)
    return t


def made_up():
    half = [point(10., 120.)]                                                # half a second per beat
    t = check(rep(half, [(10 + 27 * .5, 1.5)], [9.99, 10., 10.25, 12.]))
    b7, b8 = t.full[7], t.full[8]
    assert (b7['notes'][0]['near'], b7['notes'][0]['near_length']) == ('4', '3')
    assert [(x['block'], x['until_near']) for x in b8['ringing']] == [(7, '3')]                # the example given to Martynas
    assert [h['near'] for h in t.full[1]['drums']] == ['1', '1', '1 1/2'] and abs(t.full[1]['drums'][0]['beat'] - .98) < 1e-9
    assert t.full[2]['drums'][0]['near'] == '1' and all(not t.full[n]['drums'] for n in t.full if n < 0)

    t = check(rep(half, [(10., 9.)]))                                        # rings through blocks
    assert [(x['block'], x['until_block'], x['until_near']) for n in range(2, 6) for x in t.full[n]['ringing']] == [(1, 5, '3')] * 4
    t = check(rep(half, [(10., 2.)]))                                        # ends exactly on a "1"
    assert t.full[2]['ringing'] == []

    t = check(rep(half, [(7., 4.)], [9.5]))                                  # before the first "1"
    assert t.blocks[-1]['kind'] == 'lead_in' and t.full[-1]['drums'][0]['near'] == '4'
    assert t.full[-2]['notes'][0]['near'] == '3' and t.full[1]['ringing'][0]['until_near'] == '3'

    third = .5 / 3                                                           # triplets, dotted, and both at once in two sounds
    t = check(rep(half, [(10 + k * third, third) for k in range(12)], [10, 10.375, 10.5, 10.875, 11.1875]))
    assert [x['near'] for x in t.full[1]['notes'][:5]] == ['1', '1 1/3', '1 2/3', '2', '2 1/3']
    assert {x['near_length'] for x in t.full[1]['notes']} == {'1/3'}
    assert [x['near'] for x in t.full[1]['drums']] == ['1', '1 3/4', '2', '2 3/4', '3 3/8']
    t = check(rep(half, hits=[10, 10.5, 11.16, 11.5]))                       # one late hit does not make triplets
    assert t.full[1]['drums'][2]['near'] == '3 3/8'

    t = check(rep([point(0., 120.), point(9., 100.)], [(8., 2.2)], [9., 9.6]))                    # new tempo after 4.5 blocks
    assert t.blocks[5]['beats'] == 2 and t.blocks[6]['first_beat'] == 19 and t.full[6]['drums'][1]['near'] == '2'
    assert abs(t.full[5]['notes'][0]['length'] - 4) < 1e-9                 # 2 beats at 120 and 2 at 100

    # anomalous 20 to 29 s, drums already in the tempo of the drop at 29 s
    drop = [point(4., 120.), point(20., None), point(29., 125.)]
    t = check(rep(drop, [(27., 3.)], [29 + k * .48 for k in range(-16, 20)]))
    a = t.anomalous[0]
    assert (a['start'], a['end'], len(a['back']['ones']), a['back']['bpm'], a['on']['bpm']) == (20., 29., 4, 125., 120.)
    assert a['back']['fit'] > .999 and a['back']['kick_fit'] > .999 and a['on']['kick_fit'] < .3 and a['slip'] == -2.
    assert a['back']['note_fit'] is None                                     # one note is not enough
    last = [b for b in t.full.values() if b['kind'] == 'anomalous']
    assert [b['from_steady'] for b in last] == [-5, -4, -3, -2, -1] and [round(b['beats'], 6) for b in last] == [2.75, 4, 4, 4, 4] and round(last[0]['starts_at'], 6) == 2.25
    assert [h['near'] for h in last[-1]['drums']] == ['1', '2', '3', '4']
    t = check(rep([point(4., 120.), point(20., None)], hits=[21, 21.5, 22, 22.5]))                # anomalous to the end: counted on
    a = t.anomalous[0]
    assert a['back'] is None and a['on']['kick_fit'] == 1 and [b['from_steady'] for b in t.full.values() if b['kind'] == 'anomalous'][:2] == [1, 2]
    t = Track(rep([], [(1., 1.)]), [point(0., None)])                            # no grid at all: seconds only
    assert t.blocks == {} and t.anomalous[0]['back'] is t.anomalous[0]['on'] is None

    rnd = random.Random(1)
    for _ in range(300):
        s, ps = rnd.uniform(0, 5), []
        while s < 55:
            ps.append(point(round(s, 3), None if (not ps or ps[-1]['bpm']) and rnd.random() < .3 else round(rnd.uniform(70, 180), 3)))
            s += rnd.uniform(2, 30)
        if any(p['bpm'] for p in ps):
            check(rep(ps, [(round(rnd.uniform(0, 58), 4), round(rnd.uniform(.03, 2 if rnd.random() < .8 else 20), 3)) for _ in range(40)],
                      [round(rnd.uniform(0, 59), 4) for _ in range(40)]))

    noisy = [round(10 + .5 * (b + p) + rnd.gauss(0, .006), 4) for b in range(80) for p in (0, 1 / 3, 2 / 3)]
    t = check(rep(half, hits=noisy))
    n = sum(fraction(h['near']).denominator == 3 for b in t.full.values() for h in b['drums'])
    print(f'made-up cases right; triplets played 6 ms loose: {n} of 160 read as triplets')


def hidden(r, g, full):
    """call 8 blocks anomalous, at 20 places of the track: do the counts give the true blocks back? And does the fit show a wrong count?"""
    bar = 240 / g['bpm']
    right, tried, good, bad = 0, 0, [], []
    n = len(full.blocks)
    for k in range(5, n - 12, max((n - 17) // 20, 1)):
        a, b = g['time'] + (k - 1) * bar, g['time'] + (k + 7) * bar
        t = check(r, [g, point(a, None), point(b, g['bpm'])])
        tried += 1
        plain = lambda t: [[(x['hit_number'], x['near']) for x in c['drums']] + [(x['note_number'], x['near']) for x in c['notes']] for c in t.full.values()]
        right += plain(t) == plain(full) and abs(t.anomalous[0]['slip']) < 1e-6
        good.append(t.anomalous[0]['back'])
        bad.append(Track(r, [g, point(a, None), point(b, g['bpm'] * 1.03)]).anomalous[0]['back'])
        bad.append(Track(r, [g, point(a, None), point(b + bar / 8, g['bpm'])]).anomalous[0]['back'])
    span = lambda v, k: '{:.2f} to {:.2f}'.format(*(f([x[k] for x in v if x[k] is not None]) for f in (min, max)))
    print(f"  8 blocks hidden at {tried} places: {right} times the true blocks came back. fit {span(good, 'fit')}, kick_fit {span(good, 'kick_fit')}; "
          f"with the count 3% too fast: {span(bad[::2], 'fit')}, {span(bad[::2], 'kick_fit')}; half a beat off: {span(bad[1::2], 'fit')}, {span(bad[1::2], 'kick_fit')}")


if __name__ == '__main__':
    made_up()
    for f, h in zip(sys.argv[1::2], sys.argv[2::2]):
        with open(f) as a, open(h) as b:
            r, g = json.load(a), json.load(b)
        t = check(r, g)
        print(f"{f}: {len(t.blocks)} blocks, {len(r['notes'])} notes, {len(r['drums']['hits'])} hits, {sum(len(b['ringing']) for b in t.full.values())} links")
        for a in t.anomalous:
            print('  anomalous', {k: {x: y for x, y in v.items() if x != 'ones'} if isinstance(v, dict) else v for k, v in a.items()})
        if len(g) == 1 and '--quick' not in sys.argv:
            hidden(r, g[0], t)
