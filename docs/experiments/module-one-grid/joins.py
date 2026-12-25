"""Test tracks with known tempo changes, made by joining and bending real tracks whose grid is known.

    python joins.py PART N CACHE OUT       CACHE: <id>.npz and <id>.y.npy of every track (see the README)

Kinds   step     2 to 4 pieces of different tracks, joined on their "1"s
        bend     one track, a piece of it played 4 to 25% faster or slower
        cut      one track with half a beat to 7 beats taken out: same BPM, the "1" restarts
        patch    one track, 5 to 20 s covered by other sound, the same grid before and after: no change
        drift    one track whose tempo wanders by 1 to 4%: no step
Truth: [(time of the first "1", bpm), ...]. dev and test use different source tracks."""
import csv, glob, hashlib, json, os, pickle, sys
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '../../../pipeline')]
SR = 22050


def sources(cache):
    """tracks whose answer and grid.py agree all the way through, so the truth is good to about 10 ms"""
    from rescore import answers
    out = {'dev': [], 'test': []}
    old = json.load(open(f'{cache}/grids.json'))
    who = {'x%06d' % int(r['fma_track_id']): r['artist'] for r in csv.DictReader(open(f'{HERE}/licences.csv'))}
    for k, _, r in answers():
        g = old.get(k[1:])
        if not g or not g['sure']: continue
        ib = 60 / g['bpm']
        a, b = float(r['grid_beat0_s']) + int(r['one']) * 60 / float(r['bpm']), g['first']
        x = (b - a) / ib
        if abs(x - 4 * round(x / 4)) * ib > .025 or abs(g['bpm'] / float(r['bpm']) - 1) * g['dur'] > .02: continue
        side = 'test' if int(hashlib.md5(who[k].encode()).hexdigest(), 16) % 2 else 'dev'
        out[side].append((k[1:], b, g['bpm'], g['dur']))
    return out


def make(seed, side, kind, S, cache):
    r = np.random.default_rng(seed)
    pick = lambda: S[side][r.integers(len(S[side]))]
    load = lambda k: np.load(f'{cache}/{k}.y.npy').astype(np.float32) / 32767
    def piece(k, first, bpm, dur, lo, hi):
        bar = 240 / bpm; n = int((dur - first) / bar) - 2
        m = int(np.clip(round(r.uniform(lo, hi) / bar), 4, n)); i = int(r.integers(0, n - m + 1))
        return load(k)[int(round((first + i * bar) * SR)):int(round((first + (i + m) * bar) * SR))], bar
    level = lambda y: y / (np.sqrt(np.mean(y ** 2)) + 1e-6) * .12
    if kind == 'step':
        ys, truth, at, last = [], [], 0, None
        for _ in range(int(r.integers(2, 5))):
            while True:
                t = pick()
                if last is None or abs(np.log(t[2] / last)) > .03 and min(abs(np.log(t[2] / last * m)) for m in (.5, 2)) > .03: break
            y, _b = piece(*t, 20, 80); last = t[2]; truth.append((at / SR, t[2])); ys.append(level(y)); at += len(y)
        y = np.concatenate(ys)
    else:
        t = pick(); k, first, bpm, dur = t; y = load(k); bar = 240 / bpm; n = int((dur - first) / bar) - 1
        truth = [(first, bpm)]; at = lambda q: int(round((first + q * bar) * SR))
        i = int(r.integers(n // 4, max(n // 4 + 1, n // 2)))
        if kind == 'bend':
            import librosa
            j = min(n - 1, i + max(6, int(r.uniform(18, 60) / bar))); f = float(np.exp(r.choice([-1, 1]) * r.uniform(.04, .22)))
            mid = librosa.resample(y[at(i):at(j)], orig_sr=SR, target_sr=SR / f, res_type='soxr_hq'); tail = y[at(j):]
            a = at(i) / SR; b = a + len(mid) / SR
            truth.append((a, bpm * f))
            if len(tail) > 15 * SR: truth.append((b, bpm)); y = np.concatenate([y[:at(i)], mid, tail])
            else: y = np.concatenate([y[:at(i)], mid])
        elif kind == 'cut':
            q = float(r.choice([.5, 1, 1.5, 2, 2.5, 3, 5, 7, r.uniform(.3, 3.7)])); c = at(i); y = np.concatenate([y[:c], y[c + int(q * bar / 4 * SR):]])
            truth.append((c / SR + (-q / 4 % 1) * bar, bpm))
        elif kind == 'patch':
            L = int(r.uniform(5, 20) * SR); c = at(i) + int(r.uniform(0, bar) * SR); z = load(pick()[0]); o = int(r.integers(0, max(1, len(z) - L))); z = z[o:o + L]
            if r.random() < .5: z = z * np.repeat(r.random(len(z) // 500 + 1), 500)[:len(z)]
            y = y.copy(); y[c:c + len(z)] = y[c:c + len(z)] * r.choice([0, .3]) + level(z)[:len(y) - c]
        elif kind == 'drift':
            d = r.uniform(.01, .04); T = r.uniform(15, 50); u = np.arange(len(y)) / SR; p = r.uniform(0, 6.28)
            rate = 1 + d * (np.sin(2 * np.pi * u / T + p) + .5 * np.sin(2 * np.pi * u / T * 2.3)) / 1.5
            y = np.interp(np.cumsum(rate) / SR, u, y, right=0.).astype(np.float32); truth = None
    return np.clip(y, -1, 1).astype(np.float32), truth, [k if kind != 'step' else 'several']


if __name__ == '__main__':
    import grid as G, points as P
    a, n, cache, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.makedirs(out, exist_ok=True); S = sources(cache)
    if a == 0: print({k: len(v) for k, v in S.items()}, flush=True)
    kinds = ['step', 'bend', 'cut', 'patch', 'step', 'bend', 'cut', 'drift']
    jobs = [(side, i, kinds[i % 8]) for i in range(160) for side in ('dev', 'test')]
    for side, i, kind in jobs[a::n]:
        f = f'{out}/{side}{i:03d}{kind}'
        if os.path.exists(f + '.npz'): continue
        y, truth, src = make(7000 + i + 1000 * (side == 'test'), side, kind, S, cache)
        L = P.listen(y)
        np.save(f + '.y.npy', (y * 32767).astype(np.int16)); json.dump(dict(kind=kind, truth=truth, src=src), open(f + '.json', 'w'))
        np.savez(f + '.npz', on=G.onsets(y).astype(np.float32), beat=L.beat, down=L.down)
